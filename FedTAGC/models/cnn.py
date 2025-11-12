"""
Model architectures for federated learning experiments
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN_MNIST(nn.Module):
    """
    CNN for MNIST/Fashion-MNIST
    Architecture from McMahan et al. 2017
    """
    def __init__(self, num_classes=10):
        super(CNN_MNIST, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class CNN_CIFAR(nn.Module):
    """
    CNN for CIFAR-10/100
    Simple architecture for baseline comparisons
    """
    def __init__(self, num_classes=10):
        super(CNN_CIFAR, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def get_model(args):
    """
    Get model based on dataset and architecture choice
    """
    if args.model == 'cnn':
        if args.dataset in ['mnist', 'fmnist']:
            model = CNN_MNIST(num_classes=args.num_classes)
        else:
            model = CNN_CIFAR(num_classes=args.num_classes)
    
    elif args.model in ['resnet18', 'resnet34']:
        from .resnet import ResNet18, ResNet34
        if args.model == 'resnet18':
            model = ResNet18(num_classes=args.num_classes)
        else:
            model = ResNet34(num_classes=args.num_classes)
    
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    return model

