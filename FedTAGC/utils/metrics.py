"""
Fairness and performance metrics for federated learning
"""

import numpy as np
import torch


def compute_accuracy(model, data_loader, device):
    """Compute accuracy on a dataset"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
    
    accuracy = 100.0 * correct / total
    return accuracy


def compute_loss(model, data_loader, device, criterion):
    """Compute average loss on a dataset"""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(data_loader)
    return avg_loss


def compute_fairness_metrics(client_accuracies):
    """
    Compute fairness metrics from client accuracies
    
    Returns:
        metrics: Dict with fairness indicators
    """
    client_accuracies = np.array(client_accuracies)
    
    metrics = {
        'mean_accuracy': np.mean(client_accuracies),
        'std_accuracy': np.std(client_accuracies),
        'variance': np.var(client_accuracies),
        'worst_accuracy': np.min(client_accuracies),
        'best_accuracy': np.max(client_accuracies),
        'range': np.max(client_accuracies) - np.min(client_accuracies),
        'cv': np.std(client_accuracies) / (np.mean(client_accuracies) + 1e-8),  # Coefficient of variation
        'gini': compute_gini_coefficient(client_accuracies)
    }
    
    return metrics


def compute_gini_coefficient(values):
    """
    Compute Gini coefficient (inequality measure)
    0 = perfect equality, 1 = maximum inequality
    """
    values = np.sort(values)
    n = len(values)
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * values)) / (n * np.sum(values)) - (n + 1) / n
    return gini


def compute_convergence_round(history, threshold=75.0):
    """
    Find the round when global accuracy first exceeds threshold
    """
    for round_num, acc in enumerate(history['global_acc']):
        if acc >= threshold:
            return round_num + 1
    return len(history['global_acc'])

