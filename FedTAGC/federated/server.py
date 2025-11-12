"""
Federated Learning Server
Coordinates training rounds and aggregation
"""

import torch
import numpy as np
import copy
from tqdm import tqdm
from .client import Client
from .aggregators import get_aggregator


class FederatedServer:
    """
    Federated Learning Server
    Orchestrates communication rounds and evaluation
    """
    
    def __init__(self, global_model, train_loaders, test_loader, args):
        """
        Args:
            global_model: Initial global model
            train_loaders: Dict of client_id -> DataLoader
            test_loader: Global test DataLoader
            args: Configuration arguments
        """
        self.global_model = global_model.to(args.device)
        self.train_loaders = train_loaders
        self.test_loader = test_loader
        self.args = args
        self.device = args.device
        
        # Initialize clients
        self.clients = {
            client_id: Client(client_id, train_loader, args)
            for client_id, train_loader in train_loaders.items()
        }
        
        # Initialize aggregator
        self.aggregator = get_aggregator(args)
        
        # Tracking
        self.current_round = 0
        self.history = {
            'global_acc': [],
            'global_loss': [],
            'client_acc': [],
            'worst_client_acc': [],
            'variance': [],
            'fairness_metrics': []
        }
        
    def select_clients(self):
        """Randomly select clients for current round"""
        all_client_ids = list(self.clients.keys())
        selected_ids = np.random.choice(
            all_client_ids,
            size=min(self.args.num_selected, len(all_client_ids)),
            replace=False
        )
        return selected_ids.tolist()
    
    def train_round(self):
        """Execute one communication round"""
        self.current_round += 1
        
        # Select clients
        selected_client_ids = self.select_clients()
        
        # Collect updates from clients
        client_models = []
        client_gradients = []
        client_weights = []
        client_losses = []
        
        print(f"\n{'='*60}")
        print(f"Round {self.current_round}/{self.args.num_rounds}")
        print(f"Selected {len(selected_client_ids)} clients: {selected_client_ids[:5]}...")
        print(f"{'='*60}")
        
        for client_id in tqdm(selected_client_ids, desc="Client Training"):
            client = self.clients[client_id]
            
            # Copy global model to client
            local_model = copy.deepcopy(self.global_model)
            
            # Train locally
            if self.args.algorithm == 'fedprox':
                updated_params, gradient, stats = client.train(
                    local_model, 
                    global_model=self.global_model
                )
            else:
                updated_params, gradient, stats = client.train(local_model)
            
            # Collect updates
            client_models.append(updated_params)
            client_gradients.append(gradient)
            client_weights.append(stats['num_samples'])
            client_losses.append(stats['loss'])
        
        # Aggregate updates
        if self.args.algorithm in ['fedavg', 'fedprox']:
            aggregated_params, agg_stats = self.aggregator.aggregate(
                self.global_model,
                client_models,
                client_weights
            )
        elif self.args.algorithm == 'qffl':
            aggregated_params, agg_stats = self.aggregator.aggregate(
                self.global_model,
                client_models,
                client_weights,
                client_losses=client_losses
            )
        elif self.args.algorithm in ['fedmc', 'fedgh']:
            aggregated_params, agg_stats = self.aggregator.aggregate(
                self.global_model,
                client_models,
                client_weights,
                client_gradients=client_gradients
            )
        elif self.args.algorithm == 'fedtagc':
            aggregated_params, agg_stats = self.aggregator.aggregate(
                self.global_model,
                client_models,
                client_weights,
                client_gradients=client_gradients,
                client_losses=client_losses,
                client_ids=selected_client_ids
            )
        
        # Update global model
        self.global_model.load_state_dict(aggregated_params)
        
        # Print aggregation statistics
        if self.args.algorithm == 'fedtagc':
            print(f"\nFedTAGC Statistics:")
            print(f"  Avg Conflict: {agg_stats['avg_conflict']:.4f}")
            print(f"  Max Conflict: {agg_stats['max_conflict']:.4f}")
            print(f"  Projected Clients: {agg_stats['num_projected']}/{len(selected_client_ids)}")
            print(f"  Weight Range: [{min(agg_stats['adaptive_weights']):.4f}, "
                  f"{max(agg_stats['adaptive_weights']):.4f}]")
        
        return agg_stats
    
    def evaluate_global(self):
        """Evaluate global model on test set"""
        self.global_model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        
        test_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.global_model(data)
                test_loss += criterion(output, target).item()
                
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        accuracy = 100.0 * correct / total
        avg_loss = test_loss / len(self.test_loader)
        
        return accuracy, avg_loss
    
    def evaluate_clients(self):
        """Evaluate global model on each client's local test data (if available)"""
        # For simplicity, evaluate all clients on global test set
        # In practice, you might have client-specific test sets
        
        client_accuracies = []
        
        for client_id in self.clients.keys():
            # Use global test set as proxy
            accuracy, _ = self.evaluate_global()
            client_accuracies.append(accuracy)
        
        return client_accuracies
    
    def evaluate_fairness(self):
        """
        Evaluate fairness metrics
        Returns worst-client accuracy and performance variance
        """
        client_accuracies = []
        
        # Evaluate on all clients
        for client_id, client in self.clients.items():
            accuracy, _ = client.evaluate(self.global_model, self.test_loader)
            client_accuracies.append(accuracy)
        
        worst_acc = min(client_accuracies)
        variance = np.var(client_accuracies)
        
        return worst_acc, variance, client_accuracies
    
    def train(self):
        """Main training loop"""
        print(f"\n{'='*60}")
        print(f"Starting Federated Learning Training")
        print(f"Algorithm: {self.args.algorithm}")
        print(f"Total Rounds: {self.args.num_rounds}")
        print(f"Clients per Round: {self.args.num_selected}/{self.args.num_clients}")
        print(f"{'='*60}\n")
        
        for round_num in range(self.args.num_rounds):
            # Train one round
            agg_stats = self.train_round()
            
            # Evaluate every log_interval rounds
            if (round_num + 1) % self.args.log_interval == 0 or round_num == 0:
                global_acc, global_loss = self.evaluate_global()
                worst_acc, variance, client_accs = self.evaluate_fairness()
                
                # Store history
                self.history['global_acc'].append(global_acc)
                self.history['global_loss'].append(global_loss)
                self.history['worst_client_acc'].append(worst_acc)
                self.history['variance'].append(variance)
                self.history['client_acc'].append(client_accs)
                
                # Print results
                print(f"\n{'='*60}")
                print(f"Round {round_num + 1} Evaluation:")
                print(f"  Global Accuracy: {global_acc:.2f}%")
                print(f"  Global Loss: {global_loss:.4f}")
                print(f"  Worst Client Acc: {worst_acc:.2f}%")
                print(f"  Performance Variance: {variance:.4f}")
                print(f"  Client Acc Range: [{min(client_accs):.2f}%, {max(client_accs):.2f}%]")
                print(f"{'='*60}\n")
            
            # Learning rate decay
            if hasattr(self.args, 'lr_decay'):
                self.args.lr *= self.args.lr_decay
        
        # Final evaluation
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"{'='*60}\n")
        
        final_acc, final_loss = self.evaluate_global()
        final_worst, final_var, final_client_accs = self.evaluate_fairness()
        
        print(f"Final Results:")
        print(f"  Global Accuracy: {final_acc:.2f}%")
        print(f"  Worst Client Accuracy: {final_worst:.2f}%")
        print(f"  Performance Variance: {final_var:.4f}")
        
        return self.history

