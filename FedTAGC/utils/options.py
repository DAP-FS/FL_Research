"""
Configuration and argument parsing for FedTAGC experiments
Ensures reproducibility through comprehensive hyperparameter tracking
"""

import argparse
import yaml
import torch
import numpy as np
import random
import os
from datetime import datetime


def set_seed(seed):
    """
    Set random seeds for reproducibility across all libraries
    References: https://pytorch.org/docs/stable/notes/randomness.html
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU
    np.random.seed(seed)
    random.seed(seed)
    
    # Ensure deterministic behavior (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # For PyTorch >= 1.8
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_args():
    """Parse command-line arguments with defaults for reproducible experiments"""
    parser = argparse.ArgumentParser(description='FedTAGC: Federated Task-Aware Gradient Conflict Mitigation')
    
    # Experiment Settings
    parser.add_argument('--config', type=str, default=None, 
                       help='Path to YAML config file')
    parser.add_argument('--exp_name', type=str, default='fedtagc_exp',
                       help='Experiment name for logging')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device: cuda or cpu')
    parser.add_argument('--gpu_id', type=int, default=0,
                       help='GPU device ID')
    
    # Dataset Settings
    parser.add_argument('--dataset', type=str, default='cifar10',
                       choices=['mnist', 'cifar10', 'cifar100', 'fmnist'],
                       help='Dataset name')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Data directory')
    parser.add_argument('--num_classes', type=int, default=10,
                       help='Number of classes')
    
    # Non-IID Settings (Dirichlet Distribution)
    parser.add_argument('--partition', type=str, default='dirichlet',
                       choices=['iid', 'dirichlet', 'pathological'],
                       help='Data partition strategy')
    parser.add_argument('--alpha', type=float, default=0.1,
                       help='Dirichlet alpha parameter (smaller = more non-IID)')
    parser.add_argument('--min_samples', type=int, default=10,
                       help='Minimum samples per client per class')
    
    # Federated Learning Settings
    parser.add_argument('--num_clients', type=int, default=20,
                       help='Total number of clients')
    parser.add_argument('--num_selected', type=int, default=10,
                       help='Number of clients selected per round')
    parser.add_argument('--num_rounds', type=int, default=200,
                       help='Number of communication rounds')
    parser.add_argument('--local_epochs', type=int, default=5,
                       help='Number of local epochs')
    parser.add_argument('--local_bs', type=int, default=32,
                       help='Local batch size')
    
    # Model Settings
    parser.add_argument('--model', type=str, default='resnet18',
                       choices=['cnn', 'resnet18', 'resnet34'],
                       help='Model architecture')
    
    # Optimizer Settings
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.9,
                       help='SGD momentum')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--lr_decay', type=float, default=0.998,
                       help='Learning rate decay per round')
    
    # Algorithm Selection
    parser.add_argument('--algorithm', type=str, default='fedtagc',
                       choices=['fedavg', 'fedprox', 'fedmc', 'qffl', 'fedgh', 'fedtagc'],
                       help='Federated learning algorithm')
    
    # FedProx Settings
    parser.add_argument('--mu', type=float, default=0.01,
                       help='FedProx proximal term coefficient')
    
    # q-FFL Settings
    parser.add_argument('--q', type=float, default=5.0,
                       help='q-FFL fairness parameter')
    
    # FedMC Settings
    parser.add_argument('--beta_mc', type=float, default=0.5,
                       help='FedMC gradient balance coefficient')
    
    # FedTAGC Settings
    parser.add_argument('--alpha1', type=float, default=1.0,
                       help='FedTAGC loss weight coefficient')
    parser.add_argument('--alpha2', type=float, default=0.5,
                       help='FedTAGC conflict weight coefficient')
    parser.add_argument('--beta_ema', type=float, default=0.9,
                       help='EMA coefficient for conflict tracking')
    parser.add_argument('--tau', type=float, default=0.3,
                       help='Conflict threshold for projection')
    parser.add_argument('--lambda_min', type=float, default=0.01,
                       help='Minimum aggregation weight (fairness guarantee)')
    
    # Logging Settings
    parser.add_argument('--log_dir', type=str, default='./logs',
                       help='Directory for logs')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                       help='Directory for model checkpoints')
    parser.add_argument('--log_interval', type=int, default=10,
                       help='Rounds between logging')
    parser.add_argument('--save_model', action='store_true',
                       help='Save final model')
    parser.add_argument('--tensorboard', action='store_true',
                       help='Use TensorBoard logging')
    
    args = parser.parse_args()
    
    # Load from YAML config if provided
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
            args.__dict__.update(config)
    
    # Setup device
    if args.device == 'cuda' and torch.cuda.is_available():
        args.device = f'cuda:{args.gpu_id}'
    else:
        args.device = 'cpu'
    
    # Create directories
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    args.exp_name = f"{args.exp_name}_{args.algorithm}_{args.dataset}_alpha{args.alpha}_{timestamp}"
    args.log_dir = os.path.join(args.log_dir, args.exp_name)
    args.save_dir = os.path.join(args.save_dir, args.exp_name)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Save configuration
    with open(os.path.join(args.log_dir, 'config.yaml'), 'w') as f:
        yaml.dump(args.__dict__, f, default_flow_style=False)
    
    return args

