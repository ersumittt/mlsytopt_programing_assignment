"""
train_serial.py — Serial (Single-Process) Baseline Training

Part of [P2] Implementation for ML System Optimization Assignment.

Trains a CNN on CIFAR-10 using standard single-process SGD.
Logs: loss per epoch, accuracy, training time, memory usage.
Results are saved to 'results_serial.json' for benchmarking.

Usage:
    python train_serial.py --epochs 3 --batch_size 128 --lr 0.01
"""

import argparse
import json
import os
import time
import psutil
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# Model Definition: LightCNN
class LightCNN(nn.Module):
    """
    A lightweight CNN for CIFAR-10 classification.
    Architecture: 2 Conv blocks + 1 FC layer.
    ~62K parameters — optimized for CPU benchmarking while still
    demonstrating meaningful training dynamics.
    """
    def __init__(self, num_classes=10):
        super(LightCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1: 3 -> 32 channels
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 32 -> 64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# Data Loading
def get_cifar10_loaders(batch_size, data_dir='./data'):
    """Download and prepare CIFAR-10 train/test loaders."""
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train)
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, test_loader


# Training & Evaluation
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch. Returns average loss."""
    model.train()
    running_loss = 0.0
    num_batches = 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        num_batches += 1
    return running_loss / num_batches


def evaluate(model, test_loader, device):
    """Evaluate model accuracy on test set."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


# Main
def main():
    parser = argparse.ArgumentParser(description='Serial Training Baseline')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Serial] Device: {device}")
    print(f"[Serial] Epochs: {args.epochs}, Batch Size: {args.batch_size}, LR: {args.lr}")

    # Data
    train_loader, test_loader = get_cifar10_loaders(args.batch_size, args.data_dir)
    print(f"[Serial] Training samples: {len(train_loader.dataset)}")

    # Model (use same seed for reproducibility)
    torch.manual_seed(42)
    model = LightCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Serial] Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)

    # Training Loop
    results = {
        'mode': 'serial',
        'num_workers': 1,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'lr': args.lr,
        'model_params': total_params,
        'epoch_losses': [],
        'epoch_accuracies': [],
        'epoch_times': [],
        'total_time': 0.0,
        'peak_memory_mb': 0.0,
    }

    process = psutil.Process(os.getpid())
    total_start = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        avg_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        epoch_time = time.time() - epoch_start

        accuracy = evaluate(model, test_loader, device)
        mem_mb = process.memory_info().rss / (1024 * 1024)

        results['epoch_losses'].append(avg_loss)
        results['epoch_accuracies'].append(accuracy)
        results['epoch_times'].append(epoch_time)
        results['peak_memory_mb'] = max(results['peak_memory_mb'], mem_mb)

        print(f"  Epoch {epoch+1}/{args.epochs} | "
              f"Loss: {avg_loss:.4f} | Acc: {accuracy:.2f}% | "
              f"Time: {epoch_time:.2f}s | Mem: {mem_mb:.1f} MB")

    results['total_time'] = time.time() - total_start
    results['final_accuracy'] = results['epoch_accuracies'][-1]
    throughput = len(train_loader.dataset) * args.epochs / results['total_time']
    results['throughput_samples_per_sec'] = throughput

    print(f"\n[Serial] Total Training Time: {results['total_time']:.2f}s")
    print(f"[Serial] Final Accuracy: {results['final_accuracy']:.2f}%")
    print(f"[Serial] Throughput: {throughput:.1f} samples/sec")
    print(f"[Serial] Peak Memory: {results['peak_memory_mb']:.1f} MB")

    # Save results
    with open('results_serial.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("[Serial] Results saved to results_serial.json")


if __name__ == '__main__':
    main()
