"""
Federated data loader with Dirichlet-based non-IID partitioning
Implements standard partition protocols from literature
References: Hsu et al. 2019, Li et al. 2020
"""

import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset
import os
import ssl

# Fix SSL certificate verification issue on macOS
ssl._create_default_https_context = ssl._create_unverified_context

class DirichletPartitioner:
    """
    Partition data according to Dirichlet distribution
    Implements the partitioning strategy from:
    "Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification"
    Hsu et al., 2019
    """
    
    def __init__(self, targets, num_clients, alpha, min_samples=10, seed=42):
        """
        Args:
            targets: Array of labels for all samples
            num_clients: Number of clients (K)
            alpha: Dirichlet concentration parameter (smaller = more heterogeneous)
            min_samples: Minimum samples per client
            seed: Random seed
        """
        self.targets = np.array(targets)
        self.num_clients = num_clients
        self.alpha = alpha
        self.min_samples = min_samples
        self.num_classes = len(np.unique(targets))
        self.seed = seed
        
        np.random.seed(seed)
        
    def partition(self):
        """
        Partition data indices according to Dirichlet distribution
        
        Returns:
            client_indices: Dict mapping client_id -> list of sample indices
            client_distributions: Dict mapping client_id -> class distribution
        """
        client_indices = {i: [] for i in range(self.num_clients)}
        client_distributions = {i: np.zeros(self.num_classes) for i in range(self.num_clients)}
        
        # For each class, distribute samples according to Dirichlet
        for c in range(self.num_classes):
            class_indices = np.where(self.targets == c)[0]
            np.random.shuffle(class_indices)
            
            # Sample proportions from Dirichlet distribution
            proportions = np.random.dirichlet(np.repeat(self.alpha, self.num_clients))
            
            # Ensure minimum samples per client
            proportions = np.array([p * (len(class_indices) - self.min_samples * self.num_clients) 
                                   for p in proportions])
            proportions += self.min_samples
            proportions = proportions / proportions.sum() * len(class_indices)
            
            # Convert to integer indices
            proportions = proportions.astype(int)
            diff = len(class_indices) - proportions.sum()
            
            # Adjust for rounding errors
            for i in range(abs(diff)):
                proportions[i % self.num_clients] += np.sign(diff)
            
            # Assign indices to clients
            start_idx = 0
            for client_id in range(self.num_clients):
                end_idx = start_idx + proportions[client_id]
                client_indices[client_id].extend(class_indices[start_idx:end_idx].tolist())
                client_distributions[client_id][c] = proportions[client_id]
                start_idx = end_idx
        
        # Shuffle each client's data
        for client_id in range(self.num_clients):
            np.random.shuffle(client_indices[client_id])
        
        return client_indices, client_distributions


def get_dataset(dataset_name, data_dir, train=True):
    """
    Load standard benchmark datasets
    
    Args:
        dataset_name: 'mnist', 'cifar10', 'cifar100', 'fmnist'
        data_dir: Directory to store/load data
        train: Whether to load training or test set
    """
    if dataset_name == 'mnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        dataset = torchvision.datasets.MNIST(
            root=data_dir, train=train, download=True, transform=transform
        )
    
    elif dataset_name == 'fmnist':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        dataset = torchvision.datasets.FashionMNIST(
            root=data_dir, train=train, download=True, transform=transform
        )
    
    elif dataset_name == 'cifar10':
        if train:
            transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=train, download=True, transform=transform
        )
    
    elif dataset_name == 'cifar100':
        if train:
            transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
            ])
        dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=train, download=True, transform=transform
        )
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return dataset


def create_federated_dataloaders(args):
    """
    Create federated data loaders for all clients
    
    Returns:
        train_loaders: Dict of client_id -> DataLoader
        test_loader: Global test DataLoader
        client_distributions: Client-wise class distributions
    """
    # Load full training dataset
    train_dataset = get_dataset(args.dataset, args.data_dir, train=True)
    test_dataset = get_dataset(args.dataset, args.data_dir, train=False)
    
    # Get targets for partitioning
    if hasattr(train_dataset, 'targets'):
        targets = train_dataset.targets
    else:
        targets = [label for _, label in train_dataset]
    
    # Partition training data
    if args.partition == 'dirichlet':
        partitioner = DirichletPartitioner(
            targets=targets,
            num_clients=args.num_clients,
            alpha=args.alpha,
            min_samples=args.min_samples,
            seed=args.seed
        )
        client_indices, client_distributions = partitioner.partition()
    
    elif args.partition == 'iid':
        # IID: shuffle and split equally
        indices = np.arange(len(train_dataset))
        np.random.shuffle(indices)
        client_indices = np.array_split(indices, args.num_clients)
        client_indices = {i: idx.tolist() for i, idx in enumerate(client_indices)}
        client_distributions = None
    
    else:
        raise ValueError(f"Unknown partition: {args.partition}")
    
    # Create DataLoaders for each client
    train_loaders = {}
    for client_id in range(args.num_clients):
        subset = Subset(train_dataset, client_indices[client_id])
        train_loaders[client_id] = DataLoader(
            subset,
            batch_size=args.local_bs,
            shuffle=True,
            num_workers=2,
            pin_memory=False,
            drop_last=False
        )
    
    # Global test loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # Print partition statistics
    print(f"\n=== Data Partition Statistics ===")
    print(f"Dataset: {args.dataset}")
    print(f"Total training samples: {len(train_dataset)}")
    print(f"Total test samples: {len(test_dataset)}")
    print(f"Number of clients: {args.num_clients}")
    print(f"Partition method: {args.partition}")
    if args.partition == 'dirichlet':
        print(f"Dirichlet alpha: {args.alpha}")
        print(f"\nSamples per client:")
        for client_id in range(min(5, args.num_clients)):
            print(f"  Client {client_id}: {len(client_indices[client_id])} samples")
            if client_distributions:
                top_classes = np.argsort(client_distributions[client_id])[-3:][::-1]
                print(f"    Top 3 classes: {top_classes} with counts {[int(client_distributions[client_id][c]) for c in top_classes]}")
    print("=================================\n")
    
    return train_loaders, test_loader, client_distributions


# Save partition for reproducibility
def save_partition(client_indices, client_distributions, save_path):
    """Save data partition for exact reproduction"""
    np.savez(
        save_path,
        client_indices=client_indices,
        client_distributions=client_distributions
    )

