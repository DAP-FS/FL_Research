# FedTAGC: Federated Task-Aware Gradient Conflict Mitigation

Official PyTorch implementation of **"Task-Aware Multi-Objective Gradient Conflict Mitigation for Fair Federated Learning"** submitted to *Future Generation Computer Systems (Elsevier)*.

## 📋 Overview

FedTAGC addresses gradient conflicts and fairness disparities in federated learning through:
- **Task-aware gradient conflict detection** using cosine similarity and EMA tracking
- **Multi-objective optimization** balancing global loss, fairness, and conflict mitigation
- **Adaptive weight allocation** with Pareto optimization
- **Selective gradient projection** for high-conflict clients

## 🚀 Key Features

- ✅ **Complete implementation** of FedTAGC and 5 baseline algorithms
- ✅ **Reproducible experiments** with fixed seeds and deterministic operations
- ✅ **Comprehensive metrics** including fairness, convergence, and conflict analysis
- ✅ **TensorBoard integration** for real-time monitoring
- ✅ **Dirichlet-based non-IID partitioning** (α = 0.1, 0.3, 0.5)
- ✅ **Multiple datasets**: MNIST, CIFAR-10, CIFAR-100, Fashion-MNIST
- ✅ **Flexible configuration** via YAML files and CLI arguments

## 📦 Installation

### Requirements
- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (recommended for GPU acceleration)

### Setup

