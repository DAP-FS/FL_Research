"""
Main script for running FedTAGC experiments
Supports all baseline algorithms and comprehensive logging
"""

import torch
import numpy as np
import os
import json
import pickle
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from utils.options import get_args, set_seed
from data.data_loader import create_federated_dataloaders
from models.cnn import get_model
from federated.server import FederatedServer
from utils.metrics import compute_fairness_metrics, compute_convergence_round
from utils.visualization import (
    plot_training_curves, 
    plot_client_distribution,
    plot_fairness_tradeoff
)


def save_results(history, args):
    """Save experiment results to disk"""
    results = {
        'args': vars(args),
        'history': history,
        'final_metrics': {
            'global_accuracy': history['global_acc'][-1],
            'global_loss': history['global_loss'][-1],
            'worst_client_accuracy': history['worst_client_acc'][-1],
            'performance_variance': history['variance'][-1],
            'convergence_round': compute_convergence_round(history, threshold=75.0)
        }
    }
    
    # Save as JSON
    json_path = os.path.join(args.save_dir, 'results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {json_path}")
    
    # Save as pickle for complete Python objects
    pickle_path = os.path.join(args.save_dir, 'results.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results (pickle) saved to {pickle_path}")
    
    return results


def print_experiment_summary(results, args):
    """Print comprehensive experiment summary"""
    print("\n" + "="*70)
    print(" " * 20 + "EXPERIMENT SUMMARY")
    print("="*70)
    
    print(f"\nExperiment Name: {args.exp_name}")
    print(f"Algorithm: {args.algorithm}")
    print(f"Dataset: {args.dataset}")
    print(f"Non-IID Alpha: {args.alpha}")
    print(f"Number of Clients: {args.num_clients}")
    print(f"Communication Rounds: {args.num_rounds}")
    print(f"Random Seed: {args.seed}")
    
    print(f"\n{'-'*70}")
    print("FINAL PERFORMANCE METRICS")
    print(f"{'-'*70}")
    
    final_metrics = results['final_metrics']
    print(f"Global Accuracy:        {final_metrics['global_accuracy']:.2f}%")
    print(f"Worst-Client Accuracy:  {final_metrics['worst_client_accuracy']:.2f}%")
    print(f"Performance Variance:   {final_metrics['performance_variance']:.4f}")
    print(f"Convergence Round:      {final_metrics['convergence_round']}")
    
    # Fairness metrics from final round
    final_client_accs = results['history']['client_acc'][-1]
    fairness_metrics = compute_fairness_metrics(final_client_accs)
    
    print(f"\n{'-'*70}")
    print("FAIRNESS METRICS")
    print(f"{'-'*70}")
    print(f"Mean Client Accuracy:   {fairness_metrics['mean_accuracy']:.2f}%")
    print(f"Std Client Accuracy:    {fairness_metrics['std_accuracy']:.2f}%")
    print(f"Best Client Accuracy:   {fairness_metrics['best_accuracy']:.2f}%")
    print(f"Worst Client Accuracy:  {fairness_metrics['worst_accuracy']:.2f}%")
    print(f"Accuracy Range:         {fairness_metrics['range']:.2f}%")
    print(f"Coefficient of Var:     {fairness_metrics['cv']:.4f}")
    print(f"Gini Coefficient:       {fairness_metrics['gini']:.4f}")
    
    print("\n" + "="*70 + "\n")


def main():
    """Main experiment execution"""
    
    # Parse arguments
    args = get_args()
    
    print("\n" + "="*70)
    print(" " * 15 + "FEDERATED LEARNING EXPERIMENT")
    print("="*70)
    print(f"\nStarting experiment: {args.exp_name}")
    print(f"Device: {args.device}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(args.gpu_id)}")
    print("="*70 + "\n")
    
    # Set random seed for reproducibility
    set_seed(args.seed)
    print(f"Random seed set to {args.seed} for reproducibility\n")
    
    # Create federated data loaders
    print("Loading and partitioning dataset...")
    train_loaders, test_loader, client_distributions = create_federated_dataloaders(args)
    
    # Save data partition for reproducibility
    partition_path = os.path.join(args.save_dir, 'data_partition.npz')
    if client_distributions is not None:
        np.savez(
            partition_path,
            client_distributions={k: v for k, v in enumerate(client_distributions.values())}
        )
        print(f"Data partition saved to {partition_path}\n")
    
    # Initialize global model
    print(f"Initializing {args.model} model...")
    global_model = get_model(args)
    num_params = sum(p.numel() for p in global_model.parameters())
    print(f"Model initialized with {num_params:,} parameters\n")
    
    # Initialize TensorBoard writer if enabled
    writer = None
    if args.tensorboard:
        writer = SummaryWriter(log_dir=args.log_dir)
        print(f"TensorBoard logging enabled at {args.log_dir}")
        print(f"Run: tensorboard --logdir={args.log_dir}\n")
    
    # Initialize federated server
    print("Initializing federated server...")
    server = FederatedServer(global_model, train_loaders, test_loader, args)
    print("Server initialized successfully\n")
    
    # Start training
    start_time = datetime.now()
    print(f"Training started at {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
        history = server.train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
        history = server.history
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
        history = server.history
    
    end_time = datetime.now()
    training_duration = end_time - start_time
    print(f"\nTraining completed at {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total training time: {training_duration}")
    
    # Log to TensorBoard
    if writer:
        for round_idx, (acc, loss, worst_acc, var) in enumerate(
            zip(history['global_acc'], history['global_loss'], 
                history['worst_client_acc'], history['variance'])
        ):
            actual_round = (round_idx + 1) * args.log_interval
            writer.add_scalar('Accuracy/Global', acc, actual_round)
            writer.add_scalar('Loss/Global', loss, actual_round)
            writer.add_scalar('Fairness/Worst_Client_Acc', worst_acc, actual_round)
            writer.add_scalar('Fairness/Variance', var, actual_round)
        
        writer.close()
        print(f"TensorBoard logs saved to {args.log_dir}")
    
    # Save results
    print("\nSaving results...")
    results = save_results(history, args)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Training curves
    curves_path = os.path.join(args.save_dir, 'training_curves.png')
    plot_training_curves(history, save_path=curves_path)
    
    # Client distribution
    final_client_accs = history['client_acc'][-1]
    dist_path = os.path.join(args.save_dir, 'client_distribution.png')
    plot_client_distribution(final_client_accs, save_path=dist_path)
    
    # Save model checkpoint if requested
    if args.save_model:
        model_path = os.path.join(args.save_dir, 'final_model.pth')
        torch.save({
            'round': args.num_rounds,
            'model_state_dict': server.global_model.state_dict(),
            'args': vars(args),
            'history': history
        }, model_path)
        print(f"Final model saved to {model_path}")
    
    # Print experiment summary
    print_experiment_summary(results, args)
    
    # Save summary to text file
    summary_path = os.path.join(args.save_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Experiment: {args.exp_name}\n")
        f.write(f"Algorithm: {args.algorithm}\n")
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Alpha: {args.alpha}\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"Training Time: {training_duration}\n\n")
        f.write(f"Final Global Accuracy: {results['final_metrics']['global_accuracy']:.2f}%\n")
        f.write(f"Final Worst-Client Accuracy: {results['final_metrics']['worst_client_accuracy']:.2f}%\n")
        f.write(f"Final Variance: {results['final_metrics']['performance_variance']:.4f}\n")
        f.write(f"Convergence Round: {results['final_metrics']['convergence_round']}\n")
    
    print(f"Experiment summary saved to {summary_path}\n")
    print("="*70)
    print("EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("="*70 + "\n")
    
    return results


if __name__ == "__main__":
    main()

