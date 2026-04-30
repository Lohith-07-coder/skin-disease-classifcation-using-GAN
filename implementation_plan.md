# Switching Dataset to DermaMNIST

The full HAM10000 dataset is 5.2GB, which is very large. A perfect alternative is **DermaMNIST**, which is a downsampled (28x28 pixels) and lightweight version of the exact same HAM10000 dataset. It is only about 20MB in size, preserves all 7 skin disease classes, and maintains the exact same data imbalance, making it ideal for testing this cGAN pipeline.

## User Review Required
Do you approve switching the dataset to DermaMNIST? 
Once approved, I will install the `medmnist` Python package and refactor the data loading code.

## Proposed Changes

### 1. Dependencies
- Install the `medmnist` package using `pip`.

### 2. Configuration (`utils/config.py`)
- Change `IMG_SIZE` from 64 to 28 (to match DermaMNIST natively) or resize it back to 64 depending on model requirements. Let's resize it to 64 so we don't have to change the cGAN architecture too much.
- Remove paths related to the manual HAM10000 download.

### 3. Dataset Loader (`data/dataset_loader.py`)
- Completely rewrite this file to import `DermaMNIST` from the `medmnist` package.
- It will automatically download the lightweight dataset in the background if it doesn't exist.

### 4. Adjust Scripts (`main.py`, `notebooks/demo.ipynb`, `app/app.py`)
- Remove the CSV loading logic since `medmnist` provides the images and labels directly.
- Update the Jupyter notebook to reflect the new dataset structure.

## Verification Plan
1. Ensure `medmnist` downloads successfully.
2. Run a small batch through the DataLoader to verify shapes.
3. Start the `main.py` pipeline to ensure the cGAN and Classifier train correctly on the new dataset.
