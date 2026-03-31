import os
import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
from itertools import cycle

# Set plot DPI
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

class Visualizer:
    """Handle all visualization tasks"""
    
    def __init__(self, save_plots=True, output_dir="plots"):
        self.save_plots = save_plots
        self.output_dir = output_dir
        if save_plots and not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def plot_distribution(self, df):
        """Plot class distribution"""
        sns.set_style("whitegrid")
        
        # Count plot
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.countplot(data=df, x="label", palette="viridis", ax=ax)
        
        ax.set_title("Distribution Types", fontsize=14, fontweight='bold')
        ax.set_xlabel("Tumor Type", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        
        for p in ax.patches:
            ax.annotate(f'{int(p.get_height())}', 
                       (p.get_x() + p.get_width() / 2., p.get_height()), 
                       ha='center', va='bottom', fontsize=11, color='black', 
                       xytext=(0, 5), textcoords='offset points')
        
        if self.save_plots:
            plt.savefig(os.path.join(self.output_dir, "distribution_count.png"), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Pie chart
        label_counts = df["label"].value_counts()
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = sns.color_palette("viridis", len(label_counts))
        
        ax.pie(label_counts, labels=label_counts.index, autopct='%1.1f%%', 
               startangle=140, colors=colors, textprops={'fontsize': 12, 'weight': 'bold'},
               wedgeprops={'edgecolor': 'black', 'linewidth': 1})
        
        ax.set_title("Distribution Types - Pie Chart", fontsize=14, fontweight='bold')
        
        if self.save_plots:
            plt.savefig(os.path.join(self.output_dir, "distribution_pie.png"), dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_sample_images(self, df, categories, num_images=5):
        """Plot sample images from each category"""
        plt.figure(figsize=(15, 12))
        
        for i, category in enumerate(categories):
            category_images = df[df['label'] == category]['image_path'].iloc[:num_images]
            
            for j, img_path in enumerate(category_images):
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                plt.subplot(len(categories), num_images, i * num_images + j + 1)
                plt.imshow(img)
                plt.axis('off')
                plt.title(category)
        
        plt.tight_layout()
        
        if self.save_plots:
            plt.savefig(os.path.join(self.output_dir, "sample_images.png"), dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_training_history(self, train_losses, test_losses, train_acc_list, test_acc_list):
        """Plot training and validation curves"""
        # Loss curves
        plt.figure(figsize=(8, 5))
        plt.plot(train_losses, label="Train Loss")
        plt.plot(test_losses, label="Test Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Loss Curve")
        plt.legend()
        
        if self.save_plots:
            plt.savefig(os.path.join(self.output_dir, "loss_curves.png"), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Accuracy curves
        plt.figure(figsize=(8, 5))
        plt.plot(train_acc_list, label="Train Accuracy")
        plt.plot(test_acc_list, label="Test Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Accuracy Curve")
        plt.legend()
        
        if self.save_plots:
            plt.savefig(os.path.join(self.output_dir, "accuracy_curves.png"), dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, cm, classes):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d",
                   xticklabels=classes,
                   yticklabels=classes,
                   cmap="Blues")
        plt.title("Confusion Matrix")
        
        if self.save_plots:
            plt.savefig(os.path.join(self.output_dir, "confusion_matrix.png"), dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_gradcam(self, model, image_tensor, target_class, device):
        """Generate Grad-CAM heatmap"""
        model.eval()
        
        # Hook for gradients and features
        gradients = []
        features = []
        
        def forward_hook(module, input, output):
            features.append(output)
        
        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])
        
        # Register hooks on the last convolutional layer
        target_layer = model.cnn[-1]  # Last layer of MobileNetV2 features
        forward_handle = target_layer.register_forward_hook(forward_hook)
        backward_handle = target_layer.register_backward_hook(backward_hook)
        
        try:
            # Forward pass
            output = model(image_tensor.unsqueeze(0).to(device))
            
            # Zero gradients and backward pass for target class
            model.zero_grad()
            class_loss = output[0, target_class]
            class_loss.backward()
            
            # Get gradients and features
            grads = gradients[0]
            feat_maps = features[0]
            
            # Global average pooling of gradients
            weights = torch.mean(grads, dim=(2, 3), keepdim=True)
            
            # Weighted combination of forward feature maps
            cam = torch.sum(weights * feat_maps, dim=1)
            cam = F.relu(cam)
            
            # Normalize and resize
            cam = cam - cam.min()
            cam = cam / cam.max()
            cam = cam.squeeze().cpu().detach().numpy()
            
            # Resize to original image size
            cam = cv2.resize(cam, (image_tensor.shape[2], image_tensor.shape[1]))
            
            return cam
        
        finally:
            # Remove hooks
            forward_handle.remove()
            backward_handle.remove()
    
    def plot_gradcam(self, model, test_dataset, test_df, label_encoder, device, num_samples=6):
        """Plot Grad-CAM visualizations for sample images"""
        model.eval()
        
        # Get samples from each class
        samples_per_class = num_samples // len(label_encoder.classes_)
        fig, axes = plt.subplots(len(label_encoder.classes_), samples_per_class, 
                                figsize=(samples_per_class * 4, len(label_encoder.classes_) * 4))
        
        if len(label_encoder.classes_) == 1:
            axes = axes.reshape(1, -1)
        
        sample_idx = 0
        
        for class_idx, class_name in enumerate(label_encoder.classes_):
            class_samples = test_df[test_df['label'] == class_name].head(samples_per_class)
            
            for col_idx, (_, row) in enumerate(class_samples.iterrows()):
                if sample_idx >= num_samples:
                    break
                    
                # Get image and true label
                img_path = row['image_path']
                true_label = row['label_encoded']
                
                # Load and preprocess image
                original_image = cv2.imread(img_path)
                original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
                
                # Get tensor version
                image_tensor, _ = test_dataset[test_df.index.get_loc(row.name)]
                
                # Generate Grad-CAM
                try:
                    cam = self.generate_gradcam(model, image_tensor, true_label, device)
                    
                    # Create heatmap and resize to match original image dimensions
                    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
                    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                    
                    # Resize heatmap to match original image dimensions
                    heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
                    
                    # Superimpose heatmap on original image
                    superimposed = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)
                    
                    # Plot
                    axes[class_idx, col_idx].imshow(superimposed)
                    axes[class_idx, col_idx].set_title(
                        f'True: {class_name}\nPred: {label_encoder.classes_[torch.argmax(model(image_tensor.unsqueeze(0).to(device))).item()]}',
                        fontsize=10
                    )
                    axes[class_idx, col_idx].axis('off')
                    
                except Exception as e:
                    print(f"Error generating Grad-CAM for {img_path}: {e}")
                    axes[class_idx, col_idx].imshow(original_image)
                    axes[class_idx, col_idx].set_title(f'Error: {class_name}', fontsize=10)
                    axes[class_idx, col_idx].axis('off')
                
                sample_idx += 1
        
        plt.tight_layout()
        
        if self.save_plots:
            plt.savefig(os.path.join(self.output_dir, "gradcam_visualizations.png"), dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, model, test_loader, label_encoder, device):
        """Plot ROC curves for multi-class classification"""
        model.eval()
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs = imgs.to(device)
                outputs = model(imgs)
                probs = F.softmax(outputs, dim=1)
                
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        
        # Binarize labels for multi-class ROC
        n_classes = len(label_encoder.classes_)
        y_test_bin = label_binarize(all_labels, classes=range(n_classes))
        
        # Compute ROC curve and ROC area for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], all_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Compute micro-average ROC curve and ROC area
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), all_probs.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Plot ROC curves
        plt.figure(figsize=(10, 8))
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'red', 'purple'])
        
        # Plot micro-average ROC curve
        plt.plot(fpr["micro"], tpr["micro"],
                label=f'Micro-average ROC (AUC = {roc_auc["micro"]:.2f})',
                color='deeppink', linestyle=':', linewidth=4)
        
        # Plot ROC curve for each class
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'ROC for {label_encoder.classes_[i]} (AUC = {roc_auc[i]:.2f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        
        if self.save_plots:
            plt.savefig(os.path.join(self.output_dir, "roc_curves.png"), dpi=300, bbox_inches='tight')
        plt.show()
        
        return roc_auc
    
    def calculate_detailed_metrics(self, y_true, y_pred, y_prob=None, label_encoder=None):
        """Calculate and print detailed metrics in the desired format"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        # Overall metrics
        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        precision_macro = precision_score(y_true, y_pred, average='macro')
        recall_macro = recall_score(y_true, y_pred, average='macro')
        
        # Calculate sensitivity and specificity
        cm = confusion_matrix(y_true, y_pred)
        n_classes = cm.shape[0]
        
        # Sensitivity (True Positive Rate) for each class
        sensitivity = []
        specificity = []
        
        for i in range(n_classes):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = cm.sum() - tp - fn - fp
            
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            sensitivity.append(sens)
            specificity.append(spec)
        
        # Overall sensitivity and specificity (macro average)
        overall_sensitivity = np.mean(sensitivity)
        overall_specificity = np.mean(specificity)
        
        # Calculate AUC if probabilities are provided
        auc_score = None
        if y_prob is not None and label_encoder is not None:
            try:
                if len(label_encoder.classes_) == 2:
                    auc_score = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    y_test_bin = label_binarize(y_true, classes=range(len(label_encoder.classes_)))
                    auc_score = roc_auc_score(y_test_bin, y_prob, average='macro', multi_class='ovr')
            except:
                auc_score = 0.0
        
        # Print overall metrics
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score: {f1_macro:.4f}")
        print(f"Precision: {precision_macro:.4f}")
        print(f"Recall: {recall_macro:.4f}")
        print(f"Sensitivity: {overall_sensitivity:.4f}")
        print(f"Specificity: {overall_specificity:.4f}")
        if auc_score is not None:
            print(f"AUC Score: {auc_score:.4f}")
        
        print("\nPer-Class Results:\n")
        
        # Per-class metrics
        for i, class_name in enumerate(label_encoder.classes_):
            # Calculate per-class precision, recall, f1
            precision = precision_score(y_true, y_pred, labels=[i], average='macro', zero_division=0)
            recall = recall_score(y_true, y_pred, labels=[i], average='macro', zero_division=0)
            f1 = f1_score(y_true, y_pred, labels=[i], average='macro', zero_division=0)
            
            print(f"{class_name}:")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  Sensitivity: {sensitivity[i]:.4f}")
            print(f"  Specificity: {specificity[i]:.4f}")
            print()
        
        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'sensitivity': overall_sensitivity,
            'specificity': overall_specificity,
            'auc_score': auc_score,
            'per_class_metrics': {
                class_name: {
                    'precision': precision_score(y_true, y_pred, labels=[i], average='macro', zero_division=0),
                    'recall': recall_score(y_true, y_pred, labels=[i], average='macro', zero_division=0),
                    'f1': f1_score(y_true, y_pred, labels=[i], average='macro', zero_division=0),
                    'sensitivity': sensitivity[i],
                    'specificity': specificity[i]
                }
                for i, class_name in enumerate(label_encoder.classes_)
            }
        }
