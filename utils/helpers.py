import os
import torch
from torchvision.utils import save_image

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def save_model(model, path):
    ensure_dir(os.path.dirname(path))
    torch.save(model.state_dict(), path)

def load_model(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    return model

def save_generated_images(images, path, nrow=8):
    ensure_dir(os.path.dirname(path))
    save_image(images, path, nrow=nrow, normalize=True)
