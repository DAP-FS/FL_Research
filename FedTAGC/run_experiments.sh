#!/bin/bash

# Comprehensive experiment script for FedTAGC paper
# Runs all algorithms on all datasets with multiple seeds

echo "=========================================="
echo "FedTAGC Reproducible Experiments"
echo "=========================================="

# Create output directory
mkdir -p experiments_output

# Define datasets and alphas
DATASETS=("cifar10" "cifar100" "mnist")
ALPHAS=(0.1 0.3 0.5)
ALGORITHMS=("fedavg" "fedprox" "qffl" "fedmc" "fedgh" "fedtagc")
SEEDS=(42 123 456 789 1024)

# CIFAR-10 Experiments
echo ""
echo "Running CIFAR-10 experiments..."
for ALPHA in "${ALPHAS[@]}"; do
    for ALG in "${ALGORITHMS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            echo "  -> Dataset: cifar10, Alpha: $ALPHA, Algorithm: $ALG, Seed: $SEED"
            python main.py \
                --dataset cifar10 \
                --alpha $ALPHA \
                --algorithm $ALG \
                --seed $SEED \
                --num_rounds 200 \
                --num_clients 20 \
                --num_selected 10 \
                --local_epochs 5 \
                --lr 0.01 \
                --model resnet18 \
                --tensorboard \
                --save_model
        done
    done
done

# CIFAR-100 Experiments
echo ""
echo "Running CIFAR-100 experiments..."
for ALPHA in "${ALPHAS[@]}"; do
    for ALG in "${ALGORITHMS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            echo "  -> Dataset: cifar100, Alpha: $ALPHA, Algorithm: $ALG, Seed: $SEED"
            python main.py \
                --dataset cifar100 \
                --num_classes 100 \
                --alpha $ALPHA \
                --algorithm $ALG \
                --seed $SEED \
                --num_rounds 300 \
                --num_clients 20 \
                --num_selected 10 \
                --local_epochs 5 \
                --lr 0.01 \
                --model resnet18 \
                --tensorboard \
                --save_model
        done
    done
done

# MNIST Experiments
echo ""
echo "Running MNIST experiments..."
for ALPHA in "${ALPHAS[@]}"; do
    for ALG in "${ALGORITHMS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            echo "  -> Dataset: mnist, Alpha: $ALPHA, Algorithm: $ALG, Seed: $SEED"
            python main.py \
                --dataset mnist \
                --alpha $ALPHA \
                --algorithm $ALG \
                --seed $SEED \
                --num_rounds 150 \
                --num_clients 20 \
                --num_selected 10 \
                --local_epochs 5 \
                --lr 0.01 \
                --model cnn \
                --tensorboard \
                --save_model
        done
    done
done

echo ""
echo "=========================================="
echo "All experiments completed!"
echo "Results saved in ./logs and ./checkpoints"
echo "=========================================="

