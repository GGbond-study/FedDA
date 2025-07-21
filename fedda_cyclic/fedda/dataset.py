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
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.num_classes = num_classes
        self.train = train
        
        self.images = os.listdir(img_dir)
        self.masks = os.listdir(mask_dir)
        
        assert len(self.images) == len(self.masks), "Error"
        
        self.transform = self._get_transform(normalize)
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])
    
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  
        
        image = self.transform(image)
        mask = self._process_mask(mask)
        
        return image, mask
    
    def _get_transform(self, normalize):
        transforms_list = [
            transforms.Resize(self.img_size),  
            transforms.ToTensor()  
        ]
        
        if normalize:
            transforms_list.append(transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ))
        
        if self.train:
            transforms_list = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(15),
                *transforms_list  
            ]
        
        return transforms.Compose(transforms_list)
    
    def _process_mask(self, mask):

        mask = mask.resize(self.img_size, resample=Image.NEAREST)

        mask = np.array(mask, dtype=np.long)

        mask = torch.from_numpy(mask)
        return mask



import os
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from PIL import Image
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
    
def load_data(
        img_dir_1 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs/CT/img",
        mask_dir_1 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs/CT/lab_index",
        img_dir_2 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs/MR/img",
        mask_dir_2 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs/MR/lab_index",
        img_dir_test_1 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs/CT/test/img",
        mask_dir_test_1 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs/CT/test/lab_index",
        img_dir_test_2 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs/MR/test/img",
        mask_dir_test_2 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs/MR/test/lab_index",
        img_size=(512, 512),
        num_classes=6,
        normalize=True,
        train_split=1,  
        random_state=42,  
        is_train=True
):
   
    dataset_1_train = SegmentationDataset(
        img_dir=img_dir_1,
        mask_dir=mask_dir_1,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_1_test = SegmentationDataset(
        img_dir=img_dir_test_1,
        mask_dir=mask_dir_test_1,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    dataset_2_train = SegmentationDataset(
        img_dir=img_dir_2,
        mask_dir=mask_dir_2,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_2_test = SegmentationDataset(
        img_dir=img_dir_test_2,
        mask_dir=mask_dir_test_2,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    train_loader_1 = DataLoader(
        dataset_1_train, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4  
    )

    train_loader_2 = DataLoader(
        dataset_2_train, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4 
    )

    test_dataset = ConcatDataset([dataset_1_test, dataset_2_test])

    test_loader = DataLoader(
        test_dataset, 
        batch_size=16, 
        shuffle=False, 
        pin_memory=True,
        num_workers=4 
    )
    
    return [train_loader_1, train_loader_2], test_loader


def load_data_3(
        img_dir_1 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/CT/img",
        mask_dir_1 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/CT/lab_index",
        img_dir_2 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/MR/img",
        mask_dir_2 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/MR/lab_index",
        img_dir_3 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/CT_2/img",
        mask_dir_3 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/CT_2/lab_index",
        img_dir_test_1 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/CT/test/img",
        mask_dir_test_1 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/CT/test/lab_index",
        img_dir_test_2 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/MR/test/img",
        mask_dir_test_2 = "/home/user/ZY_Workspace/Fed/aaai/data/mmwhs_3/MR/test/lab_index",
        img_size=(512, 512),
        num_classes=6,
        normalize=True,
        train_split=1,  
        random_state=42,  
        is_train=True
):
    
    dataset_1_train = SegmentationDataset(
        img_dir=img_dir_1,
        mask_dir=mask_dir_1,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_1_test = SegmentationDataset(
        img_dir=img_dir_test_1,
        mask_dir=mask_dir_test_1,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    dataset_2_train = SegmentationDataset(
        img_dir=img_dir_2,
        mask_dir=mask_dir_2,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_2_test = SegmentationDataset(
        img_dir=img_dir_test_2,
        mask_dir=mask_dir_test_2,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    dataset_3_train = SegmentationDataset(
        img_dir=img_dir_3,
        mask_dir=mask_dir_3,
        img_size=img_size,
        num_classes=num_classes,
    )

    train_loader_1 = DataLoader(
        dataset_1_train, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4  
    )

    train_loader_2 = DataLoader(
        dataset_2_train, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4  
    )

    train_loader_3 = DataLoader(
        dataset_3_train, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4 
    )

    test_dataset = ConcatDataset([dataset_1_test, dataset_2_test])

    test_loader = DataLoader(
        test_dataset, 
        batch_size=16, 
        shuffle=False, 
        pin_memory=True,
        num_workers=4  
    )
    
    return [train_loader_1, train_loader_2, train_loader_3], test_loader


def load_data_cs_2(
        img_dir_1 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_2/chaos/images",
        mask_dir_1 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_2/chaos/masks",
        img_dir_2 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_2/synapse/images",
        mask_dir_2 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_2/synapse/masks",
        img_dir_test_1 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_2/chaos/test/images",
        mask_dir_test_1 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_2/chaos/test/masks",
        img_dir_test_2 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_2/synapse/test/images",
        mask_dir_test_2 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_2/synapse/test/masks",
        img_size=(512, 512),
        num_classes=5,
        normalize=True,
        train_split=1,  
        random_state=42,  
        is_train=True,
        dataset = 'fed'
):
    dataset_1_train = SegmentationDataset(
        img_dir=img_dir_1,
        mask_dir=mask_dir_1,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_1_test = SegmentationDataset(
        img_dir=img_dir_test_1,
        mask_dir=mask_dir_test_1,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    dataset_2_train = SegmentationDataset(
        img_dir=img_dir_2,
        mask_dir=mask_dir_2,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_2_test = SegmentationDataset(
        img_dir=img_dir_test_2,
        mask_dir=mask_dir_test_2,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    train_loader_1 = DataLoader(
        dataset_1_train, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4 
    )

    train_loader_2 = DataLoader(
        dataset_2_train, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4 
    )

    test_dataset = ConcatDataset([dataset_1_test, dataset_2_test])

    test_loader = DataLoader(
        test_dataset, 
        batch_size=16, 
        shuffle=False, 
        pin_memory=True,
        num_workers=4  
    )

    test_loader_1 = DataLoader(
        dataset_1_test, 
        batch_size=16, 
        shuffle=False, 
        pin_memory=True,
        num_workers=4 
    )

    test_loader_2 = DataLoader(
        dataset_2_test, 
        batch_size=16, 
        shuffle=False, 
        pin_memory=True,
        num_workers=4  
    )

    if dataset == 'fed':
        return [train_loader_1, train_loader_2], test_loader
    elif dataset == 'chaos':
        return train_loader_1, test_loader_1
    elif dataset == 'synapse':
        return train_loader_2, test_loader_2
    

from torch.utils.data import Subset


def load_data_cs_4(
        img_dir_1 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/chaos_1/images",
        mask_dir_1 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/chaos_1/masks",
        img_dir_2 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/synapse_1/images",
        mask_dir_2 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/synapse_1/masks",
        img_dir_3 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/chaos_2/images",
        mask_dir_3 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/chaos_2/masks",
        img_dir_4 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/synapse_2/images",
        mask_dir_4 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/synapse_2/masks",
        img_dir_test_1 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/chaos_1/test/images",
        mask_dir_test_1 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/chaos_1/test/masks",
        img_dir_test_2 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/synapse_1/test/images",
        mask_dir_test_2 = "/home/user/ZY_Workspace/Fed/aaai/data/chaos_synapse_4/synapse_1/test/masks",
        img_size=(512, 512),
        num_classes=5,
        normalize=True,
        train_split=1,  
        random_state=42, 
        is_train=True,
        dataset = 'fed'
):
    
    dataset_1 = SegmentationDataset(
        img_dir=img_dir_1,
        mask_dir=mask_dir_1,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_2 = SegmentationDataset(
        img_dir=img_dir_2,
        mask_dir=mask_dir_2,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_3 = SegmentationDataset(
        img_dir=img_dir_3,
        mask_dir=mask_dir_3,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_4 = SegmentationDataset(
        img_dir=img_dir_4,
        mask_dir=mask_dir_4,
        img_size=img_size,
        num_classes=num_classes,
    )

    dataset_1_test = SegmentationDataset(
        img_dir=img_dir_test_1,
        mask_dir=mask_dir_test_1,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    dataset_2_test = SegmentationDataset(
        img_dir=img_dir_test_2,
        mask_dir=mask_dir_test_2,
        img_size=img_size,
        num_classes=num_classes,
        train=False,
    )

    train_loader_1 = DataLoader(
        dataset_1, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4  
    )

    train_loader_1_part2 = DataLoader(
        dataset_2, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4  
    )

    train_loader_2_part1 = DataLoader(
        dataset_3, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4  
    )

    train_loader_2_part2 = DataLoader(
        dataset_4, 
        batch_size=4, 
        shuffle=True, 
        pin_memory=True,
        num_workers=4 
    )

    test_loader_1 = DataLoader(
        dataset_1_test, 
        batch_size=16, 
        shuffle=False, 
        pin_memory=True,
        num_workers=4  
    )

    test_loader_2 = DataLoader(
        dataset_2_test, 
        batch_size=16, 
        shuffle=False, 
        pin_memory=True,
        num_workers=4  
    )

    test_dataset_1_2 = ConcatDataset([dataset_1_test, dataset_2_test])
    test_loader_1_2 = DataLoader(
        test_dataset_1_2, 
        batch_size=16, 
        shuffle=False, 
        pin_memory=True,
        num_workers=4  
    )

    if dataset == 'fed':
        return [train_loader_1, train_loader_1_part2, train_loader_2_part1, train_loader_2_part2], test_loader_1_2
    elif dataset == 'group1':
        return [train_loader_1, train_loader_2_part1], test_loader_1_2
    elif dataset == 'group2':
        return [train_loader_1_part2, train_loader_2_part2], test_loader_1_2
    elif dataset == 'dataset1_part1':
        return train_loader_1, test_loader_1
    elif dataset == 'dataset1_part2':
        return train_loader_1_part2, test_loader_1
    elif dataset == 'dataset2_part1':
        return train_loader_2_part1, test_loader_2
    elif dataset == 'dataset2_part2':
        return train_loader_2_part2, test_loader_2