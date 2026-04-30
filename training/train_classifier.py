import os
import torch
import torch.nn as nn
from models.classifier import ResNet18Classifier
from utils.config import Config
from utils.helpers import save_model

def train_classifier(train_loader, val_loader):
    model = ResNet18Classifier(num_classes=Config.NUM_CLASSES).to(Config.DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.CLASSIFIER_LR)
    
    print("Starting Classifier training...")
    best_acc = 0.0
    
    train_losses = []
    val_accuracies = []
    
    for epoch in range(Config.CLASSIFIER_EPOCHS):
        model.train()
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(Config.DEVICE), labels.to(Config.DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        val_acc = 100 * correct / total
        val_accuracies.append(val_acc)
        
        print(f"Epoch [{epoch+1}/{Config.CLASSIFIER_EPOCHS}], Loss: {epoch_loss:.4f}, Val Accuracy: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_model(model, os.path.join(Config.BASE_DIR, 'saved_models', 'best_classifier.pth'))
            
    print(f"Training complete! Best Validation Accuracy: {best_acc:.2f}%")
    return model, train_losses, val_accuracies
