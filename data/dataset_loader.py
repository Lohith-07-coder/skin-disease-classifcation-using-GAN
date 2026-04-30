import os
from torch.utils.data import DataLoader
from medmnist import DermaMNIST
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

class CustomDermaMNIST(Dataset):
    def __init__(self, split, root, transform=None):
        self.dataset = DermaMNIST(split=split, download=True, root=root)
        self.transform = transform
        
        # Build df property for compatibility with existing code
        import pandas as pd
        
        # Extract all images and labels for the df
        labels = [self.dataset[i][1][0] for i in range(len(self.dataset))]
        
        from utils.config import Config
        self.df = pd.DataFrame({
            'label': labels,
            'dx': [Config.INV_CLASS_MAP[l] for l in labels]
        })

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        # label is a numpy array e.g., [0], we need the integer
        label = label[0]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_dataloader(dataset, batch_size, shuffle=True, num_workers=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
