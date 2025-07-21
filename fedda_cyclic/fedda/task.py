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


def train(net, trainloader, epochs, device, target_feature):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    criterion_bce = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    optimizer_d = optim.SGD(net.parameters(), lr=1e-6, momentum=0.9, weight_decay=0.01)

    target = target_feature
    feature_list = []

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

            random_indices = np.random.choice(target.shape[0], batch, replace=False)
            random_indices = torch.tensor(random_indices)
            other_feature = target[random_indices]
            
            true_prob, false_prob, seg_logits, feature = net(images, other_feature)

            for name, param in net.named_parameters():
                if "discriminator" in name:
                    param.requires_grad = False
            
            loss_seg = criterion(seg_logits, labels) + (criterion_bce(true_prob, true) + criterion_bce(false_prob, false))/2
            
            optimizer.zero_grad()
            loss_seg.backward()
            optimizer.step()
            
            for param in net.parameters():
                param.requires_grad = True

            for name, param in net.named_parameters():
                if "decode_head" in name:
                    param.requires_grad = False
            
            
            optimizer_d.zero_grad()
            optimizer_d.step()
            
            for param in net.parameters():
                param.requires_grad = True

            total_loss += loss_seg.item()
            feature_list.append(feature)
        avg_train_loss = total_loss / len(trainloader)
        scheduler.step(avg_train_loss)

    feature_all = torch.cat(feature_list, dim=0)

    batch_size = feature_all.shape[0]

    target_size = 256

    random_indices = torch.randperm(batch_size)[:target_size]  

    feature_reduced = feature_all[random_indices]

    print(f" {avg_train_loss:.4f}")
    return avg_train_loss, feature_reduced

def train_(net, trainloader, epochs, device):
    """Train the model on the training set."""
    os.makedirs('./feature', exist_ok=True)

    net.to(device)  # move model to GPU if available
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    
    feature_list = []
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=5, factor=0.5, verbose=True
    )
    net.train()
    total_loss = 0.0
    for _ in range(epochs):
        for batch_idx, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)
            
            feature, outputs = net(images)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            feature_list.append(feature)
            total_loss += loss.item()
        
        avg_train_loss = total_loss / len(trainloader)

        scheduler.step(avg_train_loss)

    feature_all = torch.cat(feature_list, dim=0)

    batch_size = feature_all.shape[0]

    target_size = 256

    random_indices = torch.randperm(batch_size)[:target_size]  

    feature_reduced = feature_all[random_indices]

    
    print(f"{avg_train_loss:.4f}")
    return avg_train_loss, feature_reduced


def select_client(recent_client, num_client):
    now_client = int(recent_client) 
    all_client = int(num_client)
    if now_client > all_client:
        raise ValueError("recent_client < num_client")
    
    select_client = (now_client + 1) % all_client
    return select_client

def test(model, test_loader, device, num_classes = 5, ignore_index=255):
    model.eval()
    all_dice_intersection = []
    all_dice_union = []
    class_intersection_sums = np.zeros(num_classes, dtype=np.float32)
    class_union_sums = np.zeros(num_classes, dtype=np.float32)
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            _, outputs = model(images)
            
            for sample_idx in range(len(images)):
                sample_pred = outputs[sample_idx]
                sample_target = labels[sample_idx]
                
                per_class_intersection, per_class_union = calculate_dice_per_sample(
                    sample_pred, sample_target, num_classes, ignore_index
                )

                all_dice_intersection.append(per_class_intersection)
                all_dice_union.append(per_class_union)
                
                for c in range(num_classes):
                    if c != ignore_index:
                        class_intersection_sums[c] += per_class_intersection[c]
                        class_union_sums[c] += per_class_union[c]
                
                total_samples += 1
    
    class_avg_dice = 2 * class_intersection_sums / (class_union_sums + 1e-10)  # 避免除零
    overall_mean_dice = np.mean(class_avg_dice)
    
    print("\n" + "="*50)
    print(f" {total_samples})")
    print("-"*50)
    print(":")
    for c in range(num_classes):
        print(f" {c}: {class_avg_dice[c]:.4f}")
    print("-"*50)
    print(f" (mDice): {overall_mean_dice:.4f}")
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

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    if dice_value >= save_threshold:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_filename = f"model_{dice_value:.4f}_{timestamp}.pth"
        model_path = os.path.join(model_dir, model_filename)
        
        torch.save(model.state_dict(), model_path)
        print(f"{model_path} (Dice: {dice_value:.4f})")
        
        model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
        
        if len(model_files) > max_keep:
            dice_models = []
            for file in model_files:
                try:
                    dice_part = file.split('_')[1] 
                    dice = float(dice_part)
                    dice_models.append((dice, file))
                except (IndexError, ValueError):
                    print(f" {file}")
            
            if dice_models:
                dice_models.sort()  
                smallest_dice, oldest_model = dice_models[0]
                oldest_model_path = os.path.join(model_dir, oldest_model)
                os.remove(oldest_model_path)
                
            else:
                model_files.sort(key=lambda x: os.path.getmtime(os.path.join(model_dir, x)))
                oldest_model = os.path.join(model_dir, model_files[0])
                os.remove(oldest_model)
                print(f" {oldest_model}")
                
        return True
    else:
        print(f"({dice_value:.4f})({save_threshold:.4f})")
        return False
    
