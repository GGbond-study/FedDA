import torch
import numpy as np
from tqdm import tqdm
from datetime import datetime

def calculate_dice_per_sample(pred, target, num_classes, ignore_index=255):
    """计算单个样本中每个类别的Dice系数"""
    if pred.dim() == 3:  # [C, H, W]
        pred = pred.argmax(dim=0)  # 转换为[H, W]
        #visualize_tensor(tensor=pred*50, save_path="pred")
        #visualize_tensor(tensor=target, save_path="target")
    elif pred.dim() == 2:  # [H, W]
        pass
    else:
        raise ValueError(f"预测结果维度应为2或3，但得到{pred.dim()}")
    
    if torch.cuda.is_available() and pred.is_cuda:
        pred = pred.cpu().numpy()
        target = target.cpu().numpy()
    else:
        pred = pred.numpy()
        target = target.numpy()
    
    per_class_intersection = np.zeros(num_classes, dtype=np.float32)
    per_class_union = np.zeros(num_classes, dtype=np.float32)

    
    for c in range(num_classes):
        if c == ignore_index:
            continue
            
        pred_mask = (pred == c)
        target_mask = (target == c)
        
        intersection = np.logical_and(pred_mask, target_mask).sum()
        union = pred_mask.sum() + target_mask.sum() #- intersection
        #print(f"类别{c}的交集: {intersection}, 并集: {union}")
        
        per_class_intersection[c] = intersection
        per_class_union[c] = union
        

    
    return per_class_intersection, per_class_union


import torch
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt

def visualize_tensor(tensor, title="张量可视化", save_path=None):
    """使用matplotlib可视化张量"""
    os.makedirs(save_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    if tensor.is_cuda:
        tensor = tensor.cpu()
    plt.figure(figsize=(8, 6))
    if tensor.dim() == 2:
        plt.imshow(tensor.numpy(), cmap='gray')
        
    else:
        plt.imshow(tensor.numpy().transpose(1, 2, 0))
        
    plt.title(title)
    plt.colorbar()
    plt.savefig(f"./{save_path}/{timestamp}.png")
    #plt.show()


def evaluate_and_print_dice(model, test_loader, num_classes, device, ignore_index=255):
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
            outputs = model(images)
            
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

if __name__ == "__main__":
    # 加载模型
    # 用已知数据验证
    pred = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    target = torch.tensor([[0, 1], [1, 1]], dtype=torch.long)
    intersection, union = calculate_dice_per_sample(pred, target, num_classes=2)
    print(f"类别1 Dice: {2 * intersection[1]/union[1]:.4f}")  # 应输出0.6667



