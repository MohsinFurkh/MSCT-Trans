import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample

import config

class USDataHandler:
    """Handle data loading and preprocessing"""
    
    def __init__(self, base_path=config.BASE_PATH, categories=config.CATEGORIES):
        self.base_path = base_path
        self.categories = categories
        self.df = None
        self.le = LabelEncoder()
        
    def load_data(self):
        """Load image paths and labels"""
        image_paths = []
        labels = []
        
        for category in self.categories:
            category_path = os.path.join(self.base_path, category)
            if os.path.exists(category_path):
                for image_name in os.listdir(category_path):
                    image_path = os.path.join(category_path, image_name)
                    image_paths.append(image_path)
                    labels.append(category)
        
        self.df = pd.DataFrame({
            "image_path": image_paths,
            "label": labels
        })
        return self.df
    
    def balance_dataset(self):
        """Balance the dataset using upsampling"""
        if self.df is None:
            self.load_data()
            
        max_count = self.df['label'].value_counts().max()
        dfs = []
        
        for category in self.df['label'].unique():
            class_subset = self.df[self.df['label'] == category]
            class_upsampled = resample(
                class_subset,
                replace=True,
                n_samples=max_count,
                random_state=config.RANDOM_STATE
            )
            dfs.append(class_upsampled)
        
        self.df = pd.concat(dfs).sample(frac=1, random_state=config.RANDOM_STATE).reset_index(drop=True)
        return self.df
    
    def prepare_datasets(self):
        """Prepare train and test datasets"""
        if self.df is None:
            self.load_data()
            
        self.df["label_encoded"] = self.le.fit_transform(self.df["label"])
        num_classes = self.df["label_encoded"].nunique()
        
        train_df, test_df = train_test_split(
            self.df, test_size=0.2, stratify=self.df["label_encoded"], random_state=config.RANDOM_STATE
        )
        
        return train_df, test_df, num_classes

class UltrasoundDataset(Dataset):
    """Custom dataset for ultrasound images"""
    
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        img_path = self.df.iloc[idx].image_path
        label = self.df.iloc[idx].label_encoded
        
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)

def get_transforms():
    """Get data transformations"""
    train_transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ToTensor(),
    ])
    
    return train_transform, test_transform
