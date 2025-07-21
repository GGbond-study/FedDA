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
        return validity.view(-1, 1).squeeze(1)  # 展平为[B]


class Segformer(nn.Module):
    def __init__(
        self,
        num_classes=5,
        size=(512, 512),
        scale_factor=None,
        mode='bilinear',  # 建议使用双线性插值，效果更好
        align_corners=False,  # 与SegformerHead保持一致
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
        # 特征提取
        features = self.backbone(x)
        
        # 解码并生成分割图
        seg_logits = self.decode_head(features)
        
        # 调整输出大小以匹配输入图像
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
        
        # 调整输出大小以匹配输入图像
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
    


if __name__ == "__main__":
    # 修复路径
    num_class = 6
    train_loader, test_loader = load_data(num_classes=num_class)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建模型
    model = Segformer(num_classes=num_class, size=(512, 512)).to(device)
    #model.load_state_dict(torch.load('/home/user/ZY_Workspace/Fed/Model/pretrained/segformer_mit-b0_512x512_160k_ade20k_20220617_162207-c00b9603.pth')['state_dict'], strict=False)
    pretrained_dict = torch.load('/home/user/ZY_Workspace/Fed/Model/pretrained/segformer_mit-b0_512x512_160k_ade20k_20220617_162207-c00b9603.pth')['state_dict']
    model_dict = model.state_dict()

    # 过滤掉形状不匹配的键
    filtered_dict = {}
    for k, v in pretrained_dict.items():
        if k in model_dict and v.shape == model_dict[k].shape:
            filtered_dict[k] = v
    
    model.load_state_dict(filtered_dict, strict=False)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=5, factor=0.5, verbose=True
    )

    # 训练循环
    num_epochs = 100
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        val_loss, val_accuracy = evaluate_model(model, test_loader, criterion, device)
        # 使用数据加载器
        for batch_idx, (images, labels) in enumerate(train_loader[1]):
            images, labels = images.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # 计算平均训练损失
        avg_train_loss = total_loss / len(train_loader)
        
        # 验证
        evaluate_and_print_dice(model, test_loader, num_class, device)
        
        # 打印训练和验证结果
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"训练损失: {avg_train_loss:.4f}, 验证损失: {val_loss:.4f}, 验证准确率: {val_accuracy:.2f}%")
        
        # 学习率调整
        scheduler.step(val_loss)
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_segformer_model.pth')
            print(f"模型已保存，验证损失改善: {best_val_loss:.4f}")
    
    print("训练完成!")





