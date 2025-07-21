from mmseg.models.backbones import MixVisionTransformer
from mmseg.models.decode_heads import SegformerHead
from mmseg.models.segmentors import EncoderDecoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from fedda.dataset import SegmentationDataset, AutoSegmentationDataset, load_data
from fedda.test import calculate_dice_per_sample, evaluate_and_print_dice
import torch.optim as optim


class Discriminator(nn.Module):
    def __init__(self, in_channels=256, img_size=16):
        super(Discriminator, self).__init__()
        
        self.model = nn.Sequential(
            # 输入: [B, 256, 16, 16]
            nn.Conv2d(in_channels, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出: [B, 512, 8, 8]
            
            nn.Conv2d(512, 1024, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出: [B, 1024, 4, 4]
            
            nn.Conv2d(1024, 2048, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(2048),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出: [B, 2048, 2, 2]
            
            # 最终分类层
            nn.Conv2d(2048, 1, kernel_size=2, stride=1, padding=0, bias=False),
            nn.Sigmoid()
        )
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight.data, 0.0, 0.02)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight.data, 1.0, 0.02)
            nn.init.constant_(module.bias.data, 0)
    
    def forward(self, x):
        # 输入x形状: [B, 256, 16, 16]
        validity = self.model(x)
        # 输出形状: [B, 1, 1, 1]
        return validity.view(-1, 1).squeeze(1) 


class Segformer(nn.Module):
    def __init__(
        self,
        num_classes=5,
        size=(512, 512),
        scale_factor=None,
        mode='bilinear',  
        align_corners=False,  
    ):
        super().__init__()
        self.backbone = MixVisionTransformer(
            in_channels=3,
            embed_dims=32,
            num_stages=4,
            num_layers=[2, 2, 2, 2],
            num_heads=[1, 2, 5, 8],
            patch_sizes=[7, 3, 3, 3],
            sr_ratios=[8, 4, 2, 1],
            out_indices=(0, 1, 2, 3),
            mlp_ratio=4,
            qkv_bias=True,
            drop_rate=0.1,
            attn_drop_rate=0.0,
            drop_path_rate=0.1
        )
        self.decode_head = SegformerHead(
            in_channels=[32, 64, 160, 256],
            in_index=[0, 1, 2, 3],
            channels=256,
            dropout_ratio=0.1,
            num_classes=num_classes,
            norm_cfg=dict(type='SyncBN', requires_grad=True),
            align_corners=False,
            loss_decode=dict(
                type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0
            )
        )
        self.discriminator = Discriminator()
        self.size = size
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x, other_feature = None):
     
        features = self.backbone(x)
        
        seg_logits = self.decode_head(features)
        
        if self.scale_factor is not None:
            seg_logits = F.interpolate(
                seg_logits, 
                scale_factor=self.scale_factor,
                mode=self.mode,
                align_corners=self.align_corners
            )
        elif self.size is not None:
            seg_logits = F.interpolate(
                seg_logits, 
                size=self.size,
                mode=self.mode,
                align_corners=self.align_corners
            )
        if other_feature == None:
            return features[-1], seg_logits
        else:
            true_prob = self.discriminator(other_feature)
            false_prob = self.discriminator(features[-1])
            return true_prob, false_prob, seg_logits, features[-1]
    
    def logits_from_features(self, features):
        seg_logits = self.decode_head(features)
        
        if self.scale_factor is not None:
            seg_logits = F.interpolate(
                seg_logits, 
                scale_factor=self.scale_factor,
                mode=self.mode,
                align_corners=self.align_corners
            )
        elif self.size is not None:
            seg_logits = F.interpolate(
                seg_logits, 
                size=self.size,
                mode=self.mode,
                align_corners=self.align_corners
            )
        return seg_logits
    

def evaluate_model(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs, 1)
            total += labels.numel()
            correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy
    





