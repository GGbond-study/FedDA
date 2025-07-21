import os
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from PIL import Image
import numpy as np
import torchvision.transforms as transforms


class SegmentationDataset(Dataset):
    def __init__(self, 
                 img_dir, 
                 mask_dir, 
                 img_size=(512, 512),
                 num_classes=5,
                 train=True,
                 normalize=True):
        """
        自定义语义分割数据集（不使用albumentations）
        
        参数:
            img_dir: 图像文件夹路径
            mask_dir: 掩码文件夹路径
            img_size: 输出图像尺寸
            num_classes: 类别数量
            train: 是否为训练集
            normalize: 是否对图像进行归一化
        """
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.num_classes = num_classes
        self.train = train
        
        # 获取图像和掩码文件列表
        self.images = os.listdir(img_dir)
        self.masks = os.listdir(mask_dir)
        
        # 确保图像和掩码数量一致
        assert len(self.images) == len(self.masks), "图像和掩码数量不匹配"
        
        # 定义预处理转换
        self.transform = self._get_transform(normalize)
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # 获取图像和掩码路径
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])
        
        # 读取图像和掩码
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # 假设掩码是单通道
        
        # 应用转换
        image = self.transform(image)
        mask = self._process_mask(mask)
        
        return image, mask
    
    def _get_transform(self, normalize):
        """定义图像转换（使用torchvision）"""
        transforms_list = [
            transforms.Resize(self.img_size),  # 调整尺寸
            transforms.ToTensor()  # 转换为张量并归一化到[0,1]
        ]
        
        if normalize:
            transforms_list.append(transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ))
        
        # 训练集增强
        if self.train:
            transforms_list = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(15),
                *transforms_list  # 其他转换放在增强之后
            ]
        
        return transforms.Compose(transforms_list)
    
    def _process_mask(self, mask):
        """处理掩码：调整尺寸并转换为张量"""
        # 调整掩码尺寸与图像一致
        mask = mask.resize(self.img_size, resample=Image.NEAREST)
        # 转换为numpy数组并确保类型正确
        mask = np.array(mask, dtype=np.long)
        # 转换为张量
        mask = torch.from_numpy(mask)
        return mask



import os
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from PIL import Image
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split

class AutoSegmentationDataset(Dataset):
    def __init__(self, 
                 img_dir, 
                 mask_dir, 
                 img_size=(512, 512),
                 num_classes=5,
                 is_train=True,
                 normalize=True,
                 train_split=0.8,  # 训练集比例
                 random_state=42):  # 随机种子，确保划分可重复
        """
        自定义语义分割数据集，支持自动划分训练集和测试集
        
        参数:
            img_dir: 图像文件夹路径
            mask_dir: 掩码文件夹路径
            img_size: 输出图像尺寸
            num_classes: 类别数量
            is_train: 是否为训练集
            normalize: 是否对图像进行归一化
            train_split: 训练集占比(0-1之间)
            random_state: 随机种子，确保划分可重复
        """
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.num_classes = num_classes
        self.is_train = is_train
        
        # 获取图像和掩码文件列表
        self.images = sorted(os.listdir(img_dir))
        self.masks = sorted(os.listdir(mask_dir))
        
        # 确保图像和掩码数量一致
        assert len(self.images) == len(self.masks), "图像和掩码数量不匹配"
        
        # 划分训练集和测试集
        indices = list(range(len(self.images)))
        train_indices, test_indices = train_test_split(
            indices, 
            train_size=train_split,
            random_state=random_state,
            shuffle=True
        )
        
        # 根据当前是训练集还是测试集选择对应的索引
        self.indices = train_indices if is_train else test_indices
        
        # 定义预处理转换
        self.transform = self._get_transform(normalize)
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        # 获取实际索引
        actual_idx = self.indices[idx]
        
        # 获取图像和掩码路径
        img_path = os.path.join(self.img_dir, self.images[actual_idx])
        mask_path = os.path.join(self.mask_dir, self.masks[actual_idx])
        
        # 读取图像和掩码
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # 假设掩码是单通道
        
        # 应用转换
        image = self.transform(image)
        mask = self._process_mask(mask)
        
        return image, mask
    
    def _get_transform(self, normalize):
        """定义图像转换（使用torchvision）"""
        transforms_list = [
            transforms.Resize(self.img_size),  # 调整尺寸
            transforms.ToTensor()  # 转换为张量并归一化到[0,1]
        ]
        
        if normalize:
            transforms_list.append(transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ))
        
        # 训练集增强
        if self.is_train:
            transforms_list = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(15),
                *transforms_list  # 其他转换放在增强之后
            ]
        
        return transforms.Compose(transforms_list)
    
    def _process_mask(self, mask):
        """处理掩码：调整尺寸并转换为张量"""
        # 调整掩码尺寸与图像一致
        mask = mask.resize(self.img_size, resample=Image.NEAREST)
        # 转换为numpy数组并确保类型正确
        mask = np.array(mask, dtype=np.long)
        # 转换为张量
        mask = torch.from_numpy(mask)
        return mask
    
def load_data(
        img_dir_1 = "/home/user/ZY_Workspace/Fed/data/mmwhs/CT/img",
        mask_dir_1 = "/home/user/ZY_Workspace/Fed/data/mmwhs/CT/lab_index",
        img_dir_2 = "/home/user/ZY_Workspace/Fed/data/mmwhs/MR/img",
        mask_dir_2 = "/home/user/ZY_Workspace/Fed/data/mmwhs/MR/lab_index",
        img_size=(512, 512),
        num_classes=5,
        normalize=True,
        train_split=0.8,  # 训练集比例
        random_state=42,  # 随机种子，确保划分可重复
        is_train=True
):
    # 加载数据集
    dataset_1_train = AutoSegmentationDataset(
        img_dir=img_dir_1,
        mask_dir=mask_dir_1,
        img_size=img_size,
        num_classes=num_classes,
        normalize=normalize,
        train_split=train_split,
        random_state=random_state,
        is_train=True
    )
    dataset_1_test = AutoSegmentationDataset(
        img_dir=img_dir_1,
        mask_dir=mask_dir_1,
        img_size=img_size,
        num_classes=num_classes,
        normalize=normalize,
        train_split=train_split,
        random_state=random_state,
        is_train=False
    )

    dataset_2_train = AutoSegmentationDataset(
        img_dir=img_dir_2,
        mask_dir=mask_dir_2,
        img_size=img_size,
        num_classes=num_classes,
        normalize=normalize,
        train_split=train_split,
        random_state=random_state,
        is_train=True
    )

    dataset_2_test = AutoSegmentationDataset(
        img_dir=img_dir_2,
        mask_dir=mask_dir_2,
        img_size=img_size,
        num_classes=num_classes,
        normalize=normalize,
        train_split=train_split,
        random_state=random_state,
        is_train=False
    )

    train_loader_1 = DataLoader(
        dataset_1_train, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4  # 添加多线程数据加载
    )

    train_loader_2 = DataLoader(
        dataset_2_train, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4  # 添加多线程数据加载
    )

    test_dataset = ConcatDataset([dataset_1_test, dataset_2_test])

    test_loader = DataLoader(
        test_dataset, 
        batch_size=16, 
        shuffle=False, 
        pin_memory=True,
        num_workers=4  # 添加多线程数据加载
    )
    
    return [train_loader_1, train_loader_2], test_loader


