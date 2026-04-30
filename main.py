import os
import torch
from data.dataset_loader import CustomDermaMNIST, get_dataloader
from data.preprocessing import get_cgan_transforms, get_classifier_train_transforms, get_classifier_val_transforms
from training.train_cgan import train_cgan
from training.train_classifier import train_classifier
from utils.config import Config
from utils.helpers import ensure_dir

def main():
    # Create directories
    ensure_dir(Config.DATA_DIR)
    ensure_dir(Config.PROCESSED_DIR)
    ensure_dir(os.path.join(Config.BASE_DIR, 'saved_models'))
    
    print("Initializing datasets...")
    
    # 1. Train cGAN for Data Augmentation
    print("\n--- Phase 1: Training cGAN ---")
    cgan_transform = get_cgan_transforms(Config.IMG_SIZE)
    # Using training split for cGAN
    cgan_dataset = CustomDermaMNIST(split='train', root=Config.DATA_DIR, transform=cgan_transform)
    
    cgan_loader = get_dataloader(cgan_dataset, Config.CGAN_BATCH_SIZE)
    train_cgan(cgan_loader)
    
    # 2. Train Classifier
    print("\n--- Phase 2: Training Classifier ---")
    
    clf_train_transform = get_classifier_train_transforms(Config.CLASSIFIER_IMG_SIZE)
    clf_val_transform = get_classifier_val_transforms(Config.CLASSIFIER_IMG_SIZE)
    
    # Load splits
    train_dataset = CustomDermaMNIST(split='train', root=Config.DATA_DIR, transform=clf_train_transform)
    val_dataset = CustomDermaMNIST(split='val', root=Config.DATA_DIR, transform=clf_val_transform)
    
    train_loader = get_dataloader(train_dataset, Config.CLASSIFIER_BATCH_SIZE)
    val_loader = get_dataloader(val_dataset, Config.CLASSIFIER_BATCH_SIZE, shuffle=False)
    
    train_classifier(train_loader, val_loader)
    
    print("\nPipeline Complete! To run the Streamlit app:")
    print("streamlit run app/app.py")

if __name__ == "__main__":
    main()
