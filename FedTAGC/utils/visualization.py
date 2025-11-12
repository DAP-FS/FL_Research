"""
Visualization utilities for federated learning experiments
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os


def plot_training_curves(history, save_path=None):
    """Plot training curves for accuracy and loss"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    rounds = np.arange(1, len(history['global_acc']) + 1) * 10  # Assuming log_interval=10
    
    # Global accuracy
    axes[0, 0].plot(rounds, history['global_acc'], 'b-', linewidth=2, label='Global Accuracy')
    axes[0, 0].set_xlabel('Communication Round', fontsize=12)
    axes[0, 0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0, 0].set_title('Global Test Accuracy', fontsize=14)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Global loss
    axes[0, 1].plot(rounds, history['global_loss'], 'r-', linewidth=2, label='Global Loss')
    axes[0, 1].set_xlabel('Communication Round', fontsize=12)
    axes[0, 1].set_ylabel('Loss', fontsize=12)
    axes[0, 1].set_title('Global Test Loss', fontsize=14)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Worst-client accuracy
    axes[1, 0].plot(rounds, history['worst_client_acc'], 'g-', linewidth=2, label='Worst Client')
    axes[1, 0].set_xlabel('Communication Round', fontsize=12)
    axes[1, 0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1, 0].set_title('Worst-Client Accuracy (Fairness)', fontsize=14)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Performance variance
    axes[1, 1].plot(rounds, history['variance'], 'm-', linewidth=2, label='Variance')
    axes[1, 1].set_xlabel('Communication Round', fontsize=12)
    axes[1, 1].set_ylabel('Variance', fontsize=12)
    axes[1, 1].set_title('Performance Variance Across Clients', fontsize=14)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    plt.close()


def plot_client_distribution(client_accs, save_path=None):
    """Plot distribution of client accuracies"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Box plot
    axes[0].boxplot(client_accs, vert=True)
    axes[0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0].set_title('Client Accuracy Distribution (Box Plot)', fontsize=14)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Histogram
    axes[1].hist(client_accs, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    axes[1].axvline(np.mean(client_accs), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(client_accs):.2f}%')
    axes[1].axvline(np.min(client_accs), color='green', linestyle='--', linewidth=2, label=f'Min: {np.min(client_accs):.2f}%')
    axes[1].set_xlabel('Accuracy (%)', fontsize=12)
    axes[1].set_ylabel('Number of Clients', fontsize=12)
    axes[1].set_title('Client Accuracy Distribution (Histogram)', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Client distribution plot saved to {save_path}")
    
    plt.close()


def plot_fairness_tradeoff(results_dict, save_path=None):
    """
    Plot fairness-accuracy tradeoff for multiple algorithms
    
    Args:
        results_dict: Dict of algorithm_name -> history
    """
    plt.figure(figsize=(10, 8))
    
    markers = ['o', 's', '^', 'D', 'v', '*']
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    for idx, (alg_name, history) in enumerate(results_dict.items()):
        global_acc = history['global_acc'][-1]
        worst_acc = history['worst_client_acc'][-1]
        
        plt.scatter(global_acc, worst_acc, 
                   marker=markers[idx % len(markers)],
                   color=colors[idx % len(colors)],
                   s=200, label=alg_name, alpha=0.7, edgecolors='black')
    
    plt.xlabel('Global Accuracy (%)', fontsize=14)
    plt.ylabel('Worst-Client Accuracy (%)', fontsize=14)
    plt.title('Fairness-Accuracy Tradeoff', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Fairness tradeoff plot saved to {save_path}")
    
    plt.close()


def plot_conflict_dynamics(agg_stats_history, save_path=None):
    """Plot gradient conflict dynamics over rounds (FedTAGC specific)"""
    if 'avg_conflict' not in agg_stats_history[0]:
        print("Conflict statistics not available for this algorithm")
        return
    
    rounds = np.arange(1, len(agg_stats_history) + 1)
    avg_conflicts = [stats['avg_conflict'] for stats in agg_stats_history]
    max_conflicts = [stats['max_conflict'] for stats in agg_stats_history]
    num_projected = [stats['num_projected'] for stats in agg_stats_history]
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Conflict intensity
    axes[0].plot(rounds, avg_conflicts, 'b-', linewidth=2, label='Average Conflict')
    axes[0].plot(rounds, max_conflicts, 'r--', linewidth=2, label='Max Conflict')
    axes[0].set_xlabel('Communication Round', fontsize=12)
    axes[0].set_ylabel('Conflict Intensity', fontsize=12)
    axes[0].set_title('Gradient Conflict Dynamics', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Number of projected clients
    axes[1].plot(rounds, num_projected, 'g-', linewidth=2, marker='o', markersize=4)
    axes[1].set_xlabel('Communication Round', fontsize=12)
    axes[1].set_ylabel('Number of Projected Clients', fontsize=12)
    axes[1].set_title('Clients with Gradient Projection Applied', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Conflict dynamics plot saved to {save_path}")
    
    plt.close()

