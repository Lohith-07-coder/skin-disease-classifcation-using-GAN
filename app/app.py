import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import torch
from PIL import Image
import numpy as np
from models.classifier import ResNet18Classifier
from models.cgan import Generator
from evaluation.gradcam import GradCAM, overlay_gradcam
from data.preprocessing import get_classifier_val_transforms
from utils.config import Config

st.set_page_config(page_title="Skin Disease Classifier", layout="wide")

@st.cache_resource
def load_classifier():
    model = ResNet18Classifier(num_classes=Config.NUM_CLASSES).to(Config.DEVICE)
    model_path = os.path.join(Config.BASE_DIR, 'saved_models', 'best_classifier.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
    model.eval()
    return model

@st.cache_resource
def load_generator():
    generator = Generator(Config.LATENT_DIM, Config.NUM_CLASSES, Config.IMG_SIZE, Config.CHANNELS).to(Config.DEVICE)
    model_path = os.path.join(Config.BASE_DIR, 'saved_models', 'generator.pth')
    if os.path.exists(model_path):
        generator.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
    generator.eval()
    return generator

st.title("Rare Skin Disease Classification & Generation")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Classification", "Synthetic Data Generation"])

classifier = load_classifier()

if page == "Classification":
    st.header("Image Classification with Grad-CAM")
    
    uploaded_file = st.file_uploader("Upload a skin lesion image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image', width=300)
        
        if st.button("Predict"):
            transform = get_classifier_val_transforms(Config.CLASSIFIER_IMG_SIZE)
            img_tensor = transform(image).unsqueeze(0).to(Config.DEVICE)
            
            with torch.no_grad():
                output = classifier(img_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                confidence, predicted_class = torch.max(probabilities, 0)
                
            class_name = Config.INV_CLASS_MAP[predicted_class.item()]
            
            st.success(f"Prediction: **{class_name}**")
            st.info(f"Confidence: {confidence.item():.2%}")
            
            # Grad-CAM
            st.subheader("Grad-CAM Explainability")
            try:
                target_layer = classifier.model.layer4[-1]
                grad_cam = GradCAM(classifier, target_layer)
                
                # We need to re-enable gradients for Grad-CAM
                img_tensor.requires_grad_(True)
                cam, _ = grad_cam.generate_cam(img_tensor)
                
                overlay = overlay_gradcam(img_tensor[0].detach(), cam)
                st.image(overlay, caption='Grad-CAM Heatmap', width=300)
            except Exception as e:
                st.error(f"Could not generate Grad-CAM: {str(e)}")

elif page == "Synthetic Data Generation":
    st.header("cGAN Synthetic Image Generation")
    
    generator = load_generator()
    
    selected_class = st.selectbox("Select Disease Class to Generate", Config.CLASSES)
    class_idx = Config.CLASS_MAP[selected_class]
    
    num_images = st.slider("Number of Images", 1, 16, 4)
    
    if st.button("Generate"):
        try:
            z = torch.randn(num_images, Config.LATENT_DIM).to(Config.DEVICE)
            labels = torch.full((num_images,), class_idx, dtype=torch.long).to(Config.DEVICE)
            
            with torch.no_grad():
                gen_imgs = generator(z, labels)
                
            # Denormalize
            gen_imgs = gen_imgs * 0.5 + 0.5
            
            cols = st.columns(min(num_images, 4))
            for i in range(num_images):
                img = gen_imgs[i].cpu().numpy().transpose(1, 2, 0)
                img = np.clip(img, 0, 1)
                cols[i % 4].image(img, caption=f"Synthetic {selected_class}")
        except Exception as e:
            st.error(f"Error generating images: {str(e)}. Ensure the model is trained and saved.")
