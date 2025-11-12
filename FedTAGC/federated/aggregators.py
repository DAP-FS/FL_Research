"""
Federated Learning Aggregation Algorithms
Implements: FedAvg, FedProx, FedMC, q-FFL, FedGH, and FedTAGC
"""

import torch
import torch.nn as nn
import numpy as np
import copy
from collections import OrderedDict


class BaseAggregator:
    """Base class for aggregation algorithms"""
    
    def __init__(self, args):
        self.args = args
        self.device = args.device
        
    def aggregate(self, global_model, client_models, client_weights, **kwargs):
        """
        Aggregate client models into global model
        
        Args:
            global_model: Current global model
            client_models: List of client model state_dicts
            client_weights: List of client weights (typically proportional to data size)
            **kwargs: Additional algorithm-specific parameters
            
        Returns:
            aggregated_state_dict: Aggregated model parameters
            agg_stats: Aggregation statistics
        """
        raise NotImplementedError


class FedAvgAggregator(BaseAggregator):
    """
    FedAvg: Federated Averaging
    Reference: McMahan et al., "Communication-Efficient Learning of Deep Networks 
               from Decentralized Data", AISTATS 2017
    """
    
    def aggregate(self, global_model, client_models, client_weights, **kwargs):
        # Normalize weights
        total_weight = sum(client_weights)
        weights = [w / total_weight for w in client_weights]
        
        # Weighted averaging
        aggregated_params = OrderedDict()
        
        for key in client_models[0].keys():
            aggregated_params[key] = sum(
                weights[i] * client_models[i][key].float()
                for i in range(len(client_models))
            )
        
        stats = {
            'algorithm': 'FedAvg',
            'num_clients': len(client_models),
            'weights': weights
        }
        
        return aggregated_params, stats


class FedProxAggregator(BaseAggregator):
    """
    FedProx: Proximal term added during local training
    Aggregation same as FedAvg
    Reference: Li et al., "Federated Optimization in Heterogeneous Networks", MLSys 2020
    """
    
    def aggregate(self, global_model, client_models, client_weights, **kwargs):
        # Use FedAvg aggregation
        fedavg = FedAvgAggregator(self.args)
        aggregated_params, stats = fedavg.aggregate(
            global_model, client_models, client_weights, **kwargs
        )
        stats['algorithm'] = 'FedProx'
        return aggregated_params, stats


class QFedAvgAggregator(BaseAggregator):
    """
    q-FFL: q-Fair Federated Learning
    Reference: Li et al., "Fair Resource Allocation in Federated Learning", ICLR 2020
    """
    
    def __init__(self, args):
        super().__init__(args)
        self.q = args.q  # Fairness parameter (higher q = more fairness)
        self.learning_rate = args.lr
        
    def aggregate(self, global_model, client_models, client_weights, client_losses, **kwargs):
        """
        Args:
            client_losses: List of client training losses
        """
        # Compute q-FFL weights: (L_k + eps)^q
        eps = 1e-10
        qffl_weights = [(loss + eps) ** self.q for loss in client_losses]
        
        # Normalize
        total_weight = sum(qffl_weights)
        weights = [w / total_weight for w in qffl_weights]
        
        # Weighted averaging
        aggregated_params = OrderedDict()
        
        for key in client_models[0].keys():
            aggregated_params[key] = sum(
                weights[i] * client_models[i][key].float()
                for i in range(len(client_models))
            )
        
        stats = {
            'algorithm': 'q-FFL',
            'num_clients': len(client_models),
            'weights': weights,
            'q_parameter': self.q,
            'client_losses': client_losses
        }
        
        return aggregated_params, stats


class FedMCAggregator(BaseAggregator):
    """
    FedMC: Multi-objective Federated Learning with gradient fine-tuning
    Reference: Shen et al., "Multi-objective federated learning: 
               Balancing global and local objectives", FGCS 2025
    """
    
    def __init__(self, args):
        super().__init__(args)
        self.beta = args.beta_mc  # Balance coefficient between global and local gradients
        
    def aggregate(self, global_model, client_models, client_weights, 
                  client_gradients, **kwargs):
        """
        Args:
            client_gradients: List of client gradient dictionaries
        """
        # Step 1: Compute global gradient (weighted average)
        total_weight = sum(client_weights)
        weights = [w / total_weight for w in client_weights]
        
        global_gradient = OrderedDict()
        for key in client_gradients[0].keys():
            global_gradient[key] = sum(
                weights[i] * client_gradients[i][key].float()
                for i in range(len(client_gradients))
            )
        
        # Step 2: Fine-tune each client gradient
        adjusted_gradients = []
        for i, client_grad in enumerate(client_gradients):
            adjusted_grad = OrderedDict()
            for key in client_grad.keys():
                # Balance local and global objectives
                adjusted_grad[key] = (
                    self.beta * global_gradient[key] + 
                    (1 - self.beta) * client_grad[key]
                )
            adjusted_gradients.append(adjusted_grad)
        
        # Step 3: Aggregate adjusted gradients
        aggregated_gradient = OrderedDict()
        for key in adjusted_gradients[0].keys():
            aggregated_gradient[key] = sum(
                weights[i] * adjusted_gradients[i][key].float()
                for i in range(len(adjusted_gradients))
            )
        
        # Step 4: Apply gradient to global model
        aggregated_params = OrderedDict()
        global_state = global_model.state_dict()
        
        for key in global_state.keys():
            if key in aggregated_gradient:
                aggregated_params[key] = global_state[key] - aggregated_gradient[key]
            else:
                aggregated_params[key] = global_state[key]
        
        stats = {
            'algorithm': 'FedMC',
            'num_clients': len(client_models),
            'weights': weights,
            'beta': self.beta
        }
        
        return aggregated_params, stats


class FedGHAggregator(BaseAggregator):
    """
    FedGH: Federated Gradient Harmonization with random pairwise projection
    Reference: Zhang et al., "FedGH: Federated learning with gradient 
               harmonization for non-IID data", IEEE TNNLS 2024
    """
    
    def __init__(self, args):
        super().__init__(args)
        self.projection_enabled = True
        
    def project_conflicting_gradients(self, grad_i, grad_j):
        """
        Project grad_i away from grad_j if they conflict (negative dot product)
        Based on PCGrad (Yu et al., NeurIPS 2020)
        """
        # Flatten gradients for computation
        flat_grad_i = torch.cat([g.flatten() for g in grad_i.values()])
        flat_grad_j = torch.cat([g.flatten() for g in grad_j.values()])
        
        # Compute dot product
        dot_product = torch.dot(flat_grad_i, flat_grad_j)
        
        # If conflict (negative dot product), project
        if dot_product < 0:
            # Project grad_i onto the normal plane of grad_j
            norm_j_sq = torch.dot(flat_grad_j, flat_grad_j)
            projection_coeff = dot_product / (norm_j_sq + 1e-8)
            
            # Create projected gradient dictionary
            projected_grad = OrderedDict()
            start_idx = 0
            for key, val in grad_i.items():
                num_elements = val.numel()
                end_idx = start_idx + num_elements
                
                # Extract corresponding portion from flat gradient
                val_flat = flat_grad_i[start_idx:end_idx]
                j_flat = flat_grad_j[start_idx:end_idx]
                
                # Apply projection
                projected_flat = val_flat - projection_coeff * j_flat
                projected_grad[key] = projected_flat.reshape(val.shape)
                
                start_idx = end_idx
            
            return projected_grad
        else:
            return grad_i
    
    def aggregate(self, global_model, client_models, client_weights, 
                  client_gradients, **kwargs):
        """
        Args:
            client_gradients: List of client gradient dictionaries
        """
        num_clients = len(client_gradients)
        
        # Random pairwise projection to reduce complexity from O(K^2) to O(K)
        corrected_gradients = []
        
        for i in range(num_clients):
            # Randomly select another client for conflict checking
            j = np.random.randint(0, num_clients)
            while j == i and num_clients > 1:
                j = np.random.randint(0, num_clients)
            
            # Move gradients to device
            grad_i = {k: v.to(self.device) for k, v in client_gradients[i].items()}
            grad_j = {k: v.to(self.device) for k, v in client_gradients[j].items()}
            
            # Project if conflict exists
            corrected_grad = self.project_conflicting_gradients(grad_i, grad_j)
            corrected_gradients.append(corrected_grad)
        
        # Aggregate corrected gradients with weighted averaging
        total_weight = sum(client_weights)
        weights = [w / total_weight for w in client_weights]
        
        aggregated_gradient = OrderedDict()
        for key in corrected_gradients[0].keys():
            aggregated_gradient[key] = sum(
                weights[i] * corrected_gradients[i][key].float()
                for i in range(num_clients)
            )
        
        # Apply gradient to global model
        aggregated_params = OrderedDict()
        global_state = global_model.state_dict()
        
        for key in global_state.keys():
            if key in aggregated_gradient:
                aggregated_params[key] = global_state[key] - aggregated_gradient[key]
            else:
                aggregated_params[key] = global_state[key]
        
        stats = {
            'algorithm': 'FedGH',
            'num_clients': num_clients,
            'weights': weights
        }
        
        return aggregated_params, stats


class FedTAGCAggregator(BaseAggregator):
    """
    FedTAGC: Federated Task-Aware Gradient Conflict Mitigation
    Our proposed method with multi-objective optimization for fairness
    """
    
    def __init__(self, args):
        super().__init__(args)
        self.alpha1 = args.alpha1  # Loss weight coefficient
        self.alpha2 = args.alpha2  # Conflict weight coefficient
        self.beta_ema = args.beta_ema  # EMA coefficient for conflict tracking
        self.tau = args.tau  # Conflict threshold for projection
        self.lambda_min = args.lambda_min  # Minimum weight (fairness guarantee)
        
        # Track conflict history with EMA
        self.conflict_ema = {}  # client_id -> EMA of conflict intensity
        
    def compute_cosine_similarity(self, grad_i, grad_j):
        """Compute cosine similarity between two gradients"""
        # Flatten gradients
        flat_i = torch.cat([g.flatten() for g in grad_i.values()])
        flat_j = torch.cat([g.flatten() for g in grad_j.values()])
        
        # Compute cosine similarity
        dot_product = torch.dot(flat_i, flat_j)
        norm_i = torch.norm(flat_i)
        norm_j = torch.norm(flat_j)
        
        similarity = dot_product / (norm_i * norm_j + 1e-8)
        return similarity.item()
    
    def compute_conflict_matrix(self, client_gradients):
        """
        Compute pairwise conflict intensity matrix
        C_ij = max(0, -sim(g_i, g_j))
        """
        num_clients = len(client_gradients)
        conflict_matrix = np.zeros((num_clients, num_clients))
        
        for i in range(num_clients):
            grad_i = {k: v.to(self.device) for k, v in client_gradients[i].items()}
            for j in range(i + 1, num_clients):
                grad_j = {k: v.to(self.device) for k, v in client_gradients[j].items()}
                
                similarity = self.compute_cosine_similarity(grad_i, grad_j)
                conflict = max(0, -similarity)
                
                conflict_matrix[i, j] = conflict
                conflict_matrix[j, i] = conflict
        
        return conflict_matrix
    
    def update_conflict_ema(self, client_ids, conflict_matrix):
        """Update exponential moving average of conflict intensity per client"""
        for idx, client_id in enumerate(client_ids):
            # Compute average conflict with other clients
            avg_conflict = np.mean([conflict_matrix[idx, j] 
                                   for j in range(len(client_ids)) if j != idx])
            
            # Update EMA
            if client_id not in self.conflict_ema:
                self.conflict_ema[client_id] = avg_conflict
            else:
                self.conflict_ema[client_id] = (
                    self.beta_ema * self.conflict_ema[client_id] + 
                    (1 - self.beta_ema) * avg_conflict
                )
    
    def compute_adaptive_weights(self, client_ids, client_losses):
        """
        Compute adaptive aggregation weights using multi-objective optimization
        lambda_k = exp(-alpha1 * F_k - alpha2 * C_k) / Z
        """
        weights = []
        
        for idx, client_id in enumerate(client_ids):
            loss = client_losses[idx]
            conflict = self.conflict_ema.get(client_id, 0.0)
            
            # Exponential weighting
            weight = np.exp(-self.alpha1 * loss - self.alpha2 * conflict)
            weights.append(weight)
        
        # Normalize weights
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        
        # Enforce minimum weight for fairness
        weights = [max(w, self.lambda_min) for w in weights]
        
        # Re-normalize after enforcing minimum
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        
        return weights
    
    def project_gradient(self, grad_i, grad_j):
        """
        Project grad_i away from grad_j when conflict exists
        g_i_proj = g_i - (<g_i, g_j> / ||g_j||^2) * g_j
        """
        flat_grad_i = torch.cat([g.flatten() for g in grad_i.values()])
        flat_grad_j = torch.cat([g.flatten() for g in grad_j.values()])
        
        dot_product = torch.dot(flat_grad_i, flat_grad_j)
        
        if dot_product < 0:  # Only project if conflict
            norm_j_sq = torch.dot(flat_grad_j, flat_grad_j)
            projection_coeff = dot_product / (norm_j_sq + 1e-8)
            
            projected_grad = OrderedDict()
            start_idx = 0
            for key, val in grad_i.items():
                num_elements = val.numel()
                end_idx = start_idx + num_elements
                
                val_flat = flat_grad_i[start_idx:end_idx]
                j_flat = flat_grad_j[start_idx:end_idx]
                
                projected_flat = val_flat - projection_coeff * j_flat
                projected_grad[key] = projected_flat.reshape(val.shape)
                
                start_idx = end_idx
            
            return projected_grad
        else:
            return grad_i
    
    def aggregate(self, global_model, client_models, client_weights, 
                  client_gradients, client_losses, client_ids, **kwargs):
        """
        FedTAGC Aggregation Algorithm
        
        Args:
            global_model: Current global model
            client_models: List of client model state_dicts
            client_weights: List of client data sizes
            client_gradients: List of client gradient dictionaries
            client_losses: List of client training losses
            client_ids: List of client IDs
        """
        num_clients = len(client_gradients)
        
        # Step 1: Compute conflict matrix
        conflict_matrix = self.compute_conflict_matrix(client_gradients)
        
        # Step 2: Update conflict EMA for each client
        self.update_conflict_ema(client_ids, conflict_matrix)
        
        # Step 3: Compute adaptive aggregation weights
        adaptive_weights = self.compute_adaptive_weights(client_ids, client_losses)
        
        # Step 4: Apply gradient projection for high-conflict clients
        corrected_gradients = []
        
        for i in range(num_clients):
            client_id = client_ids[i]
            conflict_intensity = self.conflict_ema.get(client_id, 0.0)
            
            grad_i = {k: v.to(self.device) for k, v in client_gradients[i].items()}
            
            # If conflict exceeds threshold, apply projection
            if conflict_intensity > self.tau:
                # Find most conflicting peer
                max_conflict_idx = np.argmax([conflict_matrix[i, j] 
                                             for j in range(num_clients) if j != i])
                if max_conflict_idx >= i:
                    max_conflict_idx += 1  # Adjust for skipping i
                
                grad_j = {k: v.to(self.device) 
                         for k, v in client_gradients[max_conflict_idx].items()}
                
                # Project gradient
                corrected_grad = self.project_gradient(grad_i, grad_j)
            else:
                corrected_grad = grad_i
            
            corrected_gradients.append(corrected_grad)
        
        # Step 5: Aggregate corrected gradients with adaptive weights
        aggregated_gradient = OrderedDict()
        for key in corrected_gradients[0].keys():
            aggregated_gradient[key] = sum(
                adaptive_weights[i] * corrected_gradients[i][key].float()
                for i in range(num_clients)
            )
        
        # Step 6: Apply gradient to global model
        aggregated_params = OrderedDict()
        global_state = global_model.state_dict()
        
        for key in global_state.keys():
            if key in aggregated_gradient:
                aggregated_params[key] = global_state[key] - aggregated_gradient[key]
            else:
                aggregated_params[key] = global_state[key]
        
        # Compute statistics
        avg_conflict = np.mean(conflict_matrix[np.triu_indices(num_clients, k=1)])
        max_conflict = np.max(conflict_matrix)
        num_projected = sum(1 for cid in client_ids 
                          if self.conflict_ema.get(cid, 0.0) > self.tau)
        
        stats = {
            'algorithm': 'FedTAGC',
            'num_clients': num_clients,
            'adaptive_weights': adaptive_weights,
            'conflict_matrix': conflict_matrix,
            'avg_conflict': avg_conflict,
            'max_conflict': max_conflict,
            'num_projected': num_projected,
            'conflict_ema': {cid: self.conflict_ema.get(cid, 0.0) for cid in client_ids}
        }
        
        return aggregated_params, stats


def get_aggregator(args):
    """Factory function to get aggregator based on algorithm"""
    if args.algorithm == 'fedavg':
        return FedAvgAggregator(args)
    elif args.algorithm == 'fedprox':
        return FedProxAggregator(args)
    elif args.algorithm == 'qffl':
        return QFedAvgAggregator(args)
    elif args.algorithm == 'fedmc':
        return FedMCAggregator(args)
    elif args.algorithm == 'fedgh':
        return FedGHAggregator(args)
    elif args.algorithm == 'fedtagc':
        return FedTAGCAggregator(args)
    else:
        raise ValueError(f"Unknown algorithm: {args.algorithm}")

