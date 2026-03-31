import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import warnings

import config
from dataset import USDataHandler, UltrasoundDataset, get_transforms
from model import MSCT_trans
from trainer import Trainer
from visualizer import Visualizer

warnings.filterwarnings("ignore")

def main():
    """Main execution function"""
    # Initialize components
    data_handler = USDataHandler()
    visualizer = Visualizer()
    
    # Load and prepare data
    print("Loading data...")
    df = data_handler.load_data()
    
    # Visualize initial distribution
    print("Visualizing data distribution...")
    visualizer.plot_distribution(df)
    visualizer.plot_sample_images(df, config.CATEGORIES)
    
    # Balance dataset
    print("Balancing dataset...")
    # df_balanced = data_handler.balance_dataset() # Kept commented matching original script
    
    # Prepare datasets
    train_df, test_df, num_classes = data_handler.prepare_datasets()
    
    # Get transformations
    train_transform, test_transform = get_transforms()
    
    # Create datasets and dataloaders
    train_dataset = UltrasoundDataset(train_df, train_transform)
    test_dataset = UltrasoundDataset(test_df, test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    # Initialize model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = MSCT_trans(num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    # Initialize trainer
    trainer = Trainer(model, device, criterion, optimizer)
    
    # Training loop
    print(f"Training model for {config.EPOCHS} epochs...")
    train_losses, test_losses = [], []
    train_acc_list, test_acc_list = [], []
    
    for epoch in range(config.EPOCHS):
        train_loss, train_acc = trainer.train_epoch(train_loader)
        test_loss, test_acc = trainer.evaluate(test_loader)
        
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        
        print(f"Epoch {epoch+1}/{config.EPOCHS} | Train Acc={train_acc:.4f} | Test Acc={test_acc:.4f}")

    # Plot training history
    print("Plotting training history...")
    visualizer.plot_training_history(train_losses, test_losses, train_acc_list, test_acc_list)

    # Final evaluation
    print("Final evaluation...")
    all_preds, all_labels = trainer.get_predictions(test_loader)

    # Get probabilities for ROC and detailed metrics
    model.eval()
    all_probs = []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = F.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())

    all_probs = np.array(all_probs)

    # Plot confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    visualizer.plot_confusion_matrix(cm, data_handler.le.classes_)

    # Plot ROC curves
    print("Generating ROC curves...")
    visualizer.plot_roc_curve(model, test_loader, data_handler.le, device)

    # Calculate and print detailed metrics
    print("\n=== Detailed Metrics ===\n")
    visualizer.calculate_detailed_metrics(all_labels, all_preds, all_probs, data_handler.le)

    # Generate Grad-CAM visualizations
    print("Generating Grad-CAM visualizations...")
    visualizer.plot_gradcam(model, test_dataset, test_df, data_handler.le, device)

    # Print classification report
    print("\n=== Classification Report ===\n")
    print(classification_report(all_labels, all_preds, target_names=data_handler.le.classes_))

if __name__ == "__main__":
    main()
