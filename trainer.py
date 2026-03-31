import torch

class Trainer:
    """Handle model training and evaluation"""
    
    def __init__(self, model, device, criterion, optimizer):
        self.model = model
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total, correct, running_loss = 0, 0, 0
        
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
        
        return running_loss / len(train_loader), correct / total
    
    def evaluate(self, test_loader):
        """Evaluate the model"""
        self.model.eval()
        t_loss, t_total, t_correct = 0, 0, 0
        
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                
                t_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                t_total += labels.size(0)
                t_correct += (preds == labels).sum().item()
        
        return t_loss / len(test_loader), t_correct / t_total
    
    def get_predictions(self, test_loader):
        """Get all predictions for evaluation"""
        all_preds, all_labels = [], []
        
        self.model.eval()
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs = imgs.to(self.device)
                outputs = self.model(imgs)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        return all_preds, all_labels
