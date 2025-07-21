import torch
import numpy as np
from tqdm import tqdm
from datetime import datetime

def calculate_dice_per_sample(pred, target, num_classes, ignore_index=255):
    
    if pred.dim() == 3:  # [C, H, W]
        pred = pred.argmax(dim=0)
    elif pred.dim() == 2:  # [H, W]
        pass
    else:
        raise ValueError(f"{pred.dim()}")
    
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
        union = pred_mask.sum() + target_mask.sum() 
        
        per_class_intersection[c] = intersection
        per_class_union[c] = union
        

    
    return per_class_intersection, per_class_union


import torch
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt

def visualize_tensor(tensor, title="vis", save_path=None):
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


def evaluate_and_print_dice(model, test_loader, num_classes, device, ignore_index=255):
    model.eval()
    all_dice_intersection = []
    all_dice_union = []
    class_intersection_sums = np.zeros(num_classes, dtype=np.float32)
    class_union_sums = np.zeros(num_classes, dtype=np.float32)
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            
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
    print(f"{total_samples})")
    print("-"*50)
    print("Dice:")
    for c in range(num_classes):
        print(f" {c}: {class_avg_dice[c]:.4f}")
    print("-"*50)
    print(f"(mDice): {overall_mean_dice:.4f}")
    print("="*50)



