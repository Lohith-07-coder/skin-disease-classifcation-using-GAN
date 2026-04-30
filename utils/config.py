import os
import torch

class Config:
    # Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
    PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
    
    # cGAN parameters
    IMG_SIZE = 64
    CHANNELS = 3
    LATENT_DIM = 100
    NUM_CLASSES = 7
    CGAN_EPOCHS = 100
    CGAN_BATCH_SIZE = 32
    CGAN_LR = 0.0002
    CGAN_B1 = 0.5
    CGAN_B2 = 0.999
    
    # Classifier parameters
    CLASSIFIER_IMG_SIZE = 224
    CLASSIFIER_BATCH_SIZE = 16
    CLASSIFIER_EPOCHS = 20
    CLASSIFIER_LR = 0.001
    
    # Device configuration
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Class mapping for HAM10000
    CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    CLASS_MAP = {c: i for i, c in enumerate(CLASSES)}
    INV_CLASS_MAP = {i: c for i, c in enumerate(CLASSES)}
