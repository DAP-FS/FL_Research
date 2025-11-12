"""
Federated Learning Client Implementation
Handles local training with support for multiple algorithms
"""

import torch
import torch.nn as nn
import torch.optim as optim
import copy
from collections import OrderedDict


class Client:
    """
    Federated Learning Client
    Supports FedAvg, FedProx, and gradient-based methods
    """
    
    def __init__(self, client_id, train_loader, args):
        """
        Args:
            client_id: Unique client identifier
            train_loader: DataLoader for local training data
            args: Configuration arguments
        """
        self.client_id = client_id
        self.train_loader = train_loader
        self.args = args
        self.device = args.device
        
        # Track local statistics
        self.num_samples = len(train_loader.dataset)
        self.local_loss = 0.0
        
    def train(self, model, global_model=None):
        """
        Perform local training
        
        Args:
            model: Local model (copy of global model)
            global_model: Reference to global model (for FedProx)
            
        Returns:
            state_dict: Updated model parameters
            gradient: Model gradient (for gradient-based aggregation)
            stats: Training statistics
        """
        model.train()
        model.to(self.device)
        
        # Setup optimizer
        optimizer = optim.SGD(
            model.parameters(),
            lr=self.args.lr,
            momentum=self.args.momentum,
            weight_decay=self.args.weight_decay
        )
        
        criterion = nn.CrossEntropyLoss()
        
        # Store initial parameters for gradient computation
        initial_params = copy.deepcopy(model.state_dict())
        
        # FedProx: store global parameters
        if self.args.algorithm == 'fedprox' and global_model is not None:
            global_params = {name: param.clone().detach() 
                           for name, param in global_model.named_parameters()}
        
        epoch_losses = []
        
        # Local training loop
        for epoch in range(self.args.local_epochs):
            batch_losses = []
            
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                
                # FedProx: add proximal term
                if self.args.algorithm == 'fedprox' and global_model is not None:
                    proximal_term = 0.0
                    for name, param in model.named_parameters():
                        proximal_term += ((param - global_params[name]) ** 2).sum()
                    loss += (self.args.mu / 2) * proximal_term
                
                loss.backward()
                optimizer.step()
                
                batch_losses.append(loss.item())
            
            epoch_losses.append(sum(batch_losses) / len(batch_losses))
        
        self.local_loss = sum(epoch_losses) / len(epoch_losses)
        
        # Compute gradient (difference between updated and initial parameters)
        gradient = OrderedDict()
        updated_params = model.state_dict()
        for key in initial_params.keys():
            gradient[key] = initial_params[key] - updated_params[key]
        
        stats = {
            'client_id': self.client_id,
            'loss': self.local_loss,
            'num_samples': self.num_samples,
            'epochs': self.args.local_epochs
        }
        
        return updated_params, gradient, stats
    
    def evaluate(self, model, test_loader):
        """
        Evaluate model on local or global test set
        
        Returns:
            accuracy: Test accuracy
            loss: Test loss
        """
        model.eval()
        model.to(self.device)
        
        criterion = nn.CrossEntropyLoss()
        test_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                test_loss += criterion(output, target).item()
                
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        accuracy = 100.0 * correct / total
        avg_loss = test_loss / len(test_loader)
        
        return accuracy, avg_loss

