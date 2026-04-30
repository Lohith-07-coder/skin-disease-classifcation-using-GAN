# Conditional GAN-based Data Augmentation Project

I have successfully generated the complete, executable project for the conditional GAN-based data augmentation for skin disease classification.

## Project Structure
The codebase follows the requested modular structure:

```
project/
├── data/
│   ├── dataset_loader.py (Loads HAM10000 images and metadata)
│   ├── preprocessing.py  (Transforms and augmentations)
├── models/
│   ├── cgan.py         (Generator and Discriminator networks)
│   ├── classifier.py   (ResNet18 implementation)
├── training/
│   ├── train_cgan.py       (GAN training pipeline)
│   ├── train_classifier.py (Classifier training pipeline)
├── evaluation/
│   ├── metrics.py        (Accuracy, precision, recall, F1, confusion matrix)
│   ├── visualization.py  (Plots for curves and distributions)
│   ├── gradcam.py        (Explainability with Grad-CAM)
├── app/
│   ├── app.py          (Streamlit frontend with Grad-CAM overlay)
├── notebooks/
│   ├── demo.ipynb      (Step-by-step Jupyter Notebook demo)
├── utils/
│   ├── config.py       (Configuration, hyperparams, and paths)
│   ├── helpers.py      (Utility functions)
└── main.py             (Entry point to run the training pipeline)
```

## Running the Project

### Prerequisites
Make sure to extract the HAM10000 dataset such that your metadata file is located at `data/raw/HAM10000_metadata.csv` and the images are in `data/raw/`.

### 1. Training Pipeline
To run the full end-to-end training pipeline (cGAN generation followed by Classifier training):
```bash
python main.py
```

### 2. Streamlit Web App
To run the Streamlit frontend which supports Image Classification (with Grad-CAM visualization) and Synthetic Data Generation:
```bash
streamlit run app/app.py
```

### 3. Jupyter Notebook Demo
To explore the step-by-step implementation, open the Jupyter Notebook:
```bash
jupyter notebook notebooks/demo.ipynb
```
The notebook includes the data loader verification, a fast cGAN training run, image visualization, and Grad-CAM examples.
