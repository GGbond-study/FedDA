"""fedavg: A Flower / PyTorch app."""

from collections import OrderedDict
import copy, os
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor
import numpy as np
from tqdm import tqdm
from .test import calculate_dice_per_sample


def train_(net, trainloader, epochs, proximal_mu, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    criterion_bce = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    #optimizer_d = optim.SGD(net.parameters(), lr=0, momentum=0.9, weight_decay=0.01)

    global_net = copy.deepcopy(net)
    global_net.eval()
    for param in global_net.parameters():
        param.requires_grad = False

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=5, factor=0.5, verbose=True
    )
    net.train()
    total_loss = 0.0
    for _ in range(epochs):
        for batch_idx, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)
            batch = images.shape[0]
            true = torch.ones(batch).to(device)
            false = torch.zeros(batch).to(device)

            other_feature, _ = global_net(images)
            #print(other_feature.shape)
            # 前向传播
            true_prob, false_prob, seg_logits = net(images, other_feature)

            #loss_cross = (criterion_bce(true_prob, true) + criterion_bce(false_prob, false))/2
            loss = criterion(seg_logits, labels) 
            
            # 反向传播和优化
            

            optimizer.zero_grad()
            loss.backward()
            # 冻结除backbone和decodehead外的所有参数
            for name, param in net.named_parameters():
                if "backbone" not in name and "decode_head" not in name:
                    param.requires_grad = False
            optimizer.step()

            # 重置所有参数的requires_grad标志
            for param in net.parameters():
                param.requires_grad = True

            #optimizer_d.zero_grad()
            #loss_cross.backward()
            # 冻结除backbone和decodehead外的所有参数
            #for name, param in net.named_parameters():
            #    if "backbone" not in name and "discriminator" not in name:
            #        param.requires_grad = False
            #optimizer_d.step()

            total_loss += (loss).item()
        
        # 计算平均训练损失
        avg_train_loss = total_loss / len(trainloader)

        scheduler.step(avg_train_loss)
    print(f"训练完成, 平均损失: {avg_train_loss:.4f}")
    return avg_train_loss


def train(net, trainloader, epochs, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    criterion_bce = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    # 将不同模块的参数分组，并设置不同的学习率
    optimizer_d = optim.SGD([
        {'params': [param for name, param in net.named_parameters() if "backbone" in name], 'lr': 1e-6},
        {'params': [param for name, param in net.named_parameters() if "discriminator" in name], 'lr': 1e-3},
    ], momentum=0.9, weight_decay=0.01)
    global_net = copy.deepcopy(net)
    global_net.eval()
    for param in global_net.parameters():
        param.requires_grad = False

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=5, factor=0.5, verbose=True
    )
    # 为 optimizer_d 添加学习率调度器
    scheduler_d = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_d, 'min', patience=5, factor=0.5, verbose=True
    )
    net.train()
    total_loss = 0.0
    total_loss_d = 0.0
    
    for _ in range(epochs):
        for batch_idx, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)
            batch = images.shape[0]
            true = torch.ones(batch).to(device)
            false = torch.zeros(batch).to(device)

            other_feature, _ = global_net(images)
            
            # 前向传播
            true_prob, false_prob, seg_logits = net(images, other_feature)

            # 1. 计算并优化分割损失（不更新判别器）
            # 冻结判别器参数
            for name, param in net.named_parameters():
                if "discriminator" in name:
                    param.requires_grad = False
            
            # 计算分割损失
            loss_seg = criterion(seg_logits, labels)
            
            optimizer.zero_grad()
            loss_seg.backward()
            optimizer.step()
            
            # 重置所有参数的requires_grad标志
            for param in net.parameters():
                param.requires_grad = True

            
            # 2. 计算并优化判别损失（不更新解码器）
            # 冻结解码器参数
            for name, param in net.named_parameters():
                if "decode_head" in name:
                    param.requires_grad = False
            
            true_prob, false_prob, seg_logits = net(images, other_feature)


            # 计算判别损失
            optimizer_d.zero_grad()
            loss_d = (criterion_bce(true_prob, true) + criterion_bce(false_prob, false))/2
            loss_d.backward()
            
            optimizer_d.step()
            
            # 重置所有参数的requires_grad标志
            for param in net.parameters():
                param.requires_grad = True
            
            total_loss += loss_seg.item()
            total_loss_d += loss_d.item()
        
        # 计算平均训练损失
        avg_train_loss = total_loss / len(trainloader)
        avg_train_loss_d = total_loss_d / len(trainloader)
        scheduler.step(avg_train_loss)
        scheduler_d.step(avg_train_loss_d)
    
    print(f"训练完成, 平均损失: {avg_train_loss:.4f}")
    return avg_train_loss



def test(model, test_loader, device, num_classes = 5, ignore_index=255):
    """评估测试集并打印每个样本的Dice系数"""
    """评估测试集并打印每个样本的Dice系数"""
    model.eval()
    all_dice_intersection = []
    all_dice_union = []
    class_intersection_sums = np.zeros(num_classes, dtype=np.float32)
    class_union_sums = np.zeros(num_classes, dtype=np.float32)
    total_samples = 0
    
    print("\n开始评估测试样本...")
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            _, outputs = model(images)
            
            for sample_idx in range(len(images)):
                sample_pred = outputs[sample_idx]
                sample_target = labels[sample_idx]
                
                # 计算Dice
                per_class_intersection, per_class_union = calculate_dice_per_sample(
                    sample_pred, sample_target, num_classes, ignore_index
                )

                all_dice_intersection.append(per_class_intersection)
                all_dice_union.append(per_class_union)
                
                # 累加类别Dice
                for c in range(num_classes):
                    if c != ignore_index:
                        class_intersection_sums[c] += per_class_intersection[c]
                        class_union_sums[c] += per_class_union[c]
                
                total_samples += 1
    
    # 计算类别平均Dice
    class_avg_dice = 2 * class_intersection_sums / (class_union_sums + 1e-10)  # 避免除零
    overall_mean_dice = np.mean(class_avg_dice)
    
    # 打印总体统计结果
    print("\n" + "="*50)
    print(f"测试集评估总结 (样本总数: {total_samples})")
    print("-"*50)
    print("每个类别的平均Dice系数:")
    for c in range(num_classes):
        print(f"类别 {c}: {class_avg_dice[c]:.4f}")
    print("-"*50)
    print(f"所有类别的平均Dice (mDice): {overall_mean_dice:.4f}")
    print("="*50)
    return overall_mean_dice

def get_weights(net):
    """Extract model parameters as numpy arrays from state_dict."""
    return [
        val.cpu().numpy()
        for name, val in net.state_dict().items()
        if "discriminator" not in name
    ]  


def set_weights(net, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def save_model_by_dice(model, model_dir, dice_value, save_threshold=0.0, max_keep=5):
    """
    根据Dice系数保存模型参数，保留Dice值高的模型，删除Dice值最小的模型
    
    参数:
        model: 要保存的模型对象
        model_dir: 模型保存的文件夹路径
        dice_value: 当前模型的Dice系数
        save_threshold: 保存模型的Dice系数阈值，默认0.0
        max_keep: 最多保留的模型数量，默认5
    """
    # 确保模型保存目录存在
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    # 检查Dice系数是否达到保存阈值
    if dice_value >= save_threshold:
        # 生成带时间戳和Dice值的模型文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_filename = f"model_{dice_value:.4f}_{timestamp}.pth"
        model_path = os.path.join(model_dir, model_filename)
        
        # 保存模型参数
        torch.save(model.state_dict(), model_path)
        print(f"模型已保存至: {model_path} (Dice: {dice_value:.4f})")
        
        # 获取目录下所有模型文件
        model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
        
        if len(model_files) > max_keep:
            # 解析每个模型文件的Dice值
            dice_models = []
            for file in model_files:
                try:
                    # 从文件名中提取Dice值（假设格式为 model_dice_XXX_XXX.pth）
                    dice_part = file.split('_')[1]  # 提取dice值部分
                    dice = float(dice_part)
                    dice_models.append((dice, file))
                except (IndexError, ValueError):
                    print(f"无法解析模型文件Dice值: {file}")
            
            # 按Dice值升序排序，找到Dice值最小的模型
            if dice_models:
                dice_models.sort()  # 升序排列，第一个是Dice最小的
                smallest_dice, oldest_model = dice_models[0]
                oldest_model_path = os.path.join(model_dir, oldest_model)
                os.remove(oldest_model_path)
                print(f"删除Dice值最小的模型: {oldest_model_path} (Dice: {smallest_dice:.4f})")
            else:
                print("无法解析模型文件的Dice值，按时间删除最旧模型")
                #  fallback: 按时间删除最旧模型
                model_files.sort(key=lambda x: os.path.getmtime(os.path.join(model_dir, x)))
                oldest_model = os.path.join(model_dir, model_files[0])
                os.remove(oldest_model)
                print(f"删除最旧模型: {oldest_model}")
                
        return True
    else:
        print(f"Dice系数({dice_value:.4f})未达到保存阈值({save_threshold:.4f})，不保存模型")
        return False

