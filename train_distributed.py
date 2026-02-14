"""
train_distributed.py — Distributed Training with Local SGD + Model Averaging
=============================================================================
Part of [P2] Implementation for ML System Optimization Assignment.

Implements Data-Parallel distributed training using Python multiprocessing:
    - Each worker trains on its data shard independently (Local SGD)
    - After each epoch, model parameters are averaged across all workers
    - This is equivalent to Federated Averaging / Local SGD optimization
    - The averaging step simulates the All-Reduce synchronization

This approach demonstrates:
    1. Data Parallelism (each worker gets 1/N of the data)
    2. Gradient aggregation (model averaging = implicit gradient averaging)
    3. BSP consistency (synchronized at epoch boundaries)

Usage:
    python train_distributed.py --num_workers 2 --epochs 3 --batch_size 128
"""

import argparse
import json
import multiprocessing as mp
import os
import time
import psutil
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset


# Model Definition (train_serial.py)
class LightCNN(nn.Module):
    """Same LightCNN architecture as train_serial.py. ~545K parameters."""
    def __init__(self, num_classes=10):
        super(LightCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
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


# Worker Process

def worker_fn(rank, world_size, args, shared_params, 
              write_barriers, read_barriers, result_queue):
    """
    Distributed training worker implementing Local SGD + Model Averaging.
    
    Protocol:
    1. All workers start with the same model weights
    2. Each worker trains on its data shard for one epoch (Local SGD)
    3. All workers write their parameters to shared memory
    4. All workers average parameters (All-Reduce simulation)
    5. Repeat until training is done
    """
    device = torch.device('cpu')
    
    # Data Loading (each worker gets a shard)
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
        root=args.data_dir, train=True, download=False, transform=transform_train)
    test_dataset = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=False, download=False, transform=transform_test)
    
    # Shard dataset: worker i gets indices [i::N]
    indices = list(range(rank, len(train_dataset), world_size))
    train_subset = Subset(train_dataset, indices)
    
    train_loader = DataLoader(train_subset, batch_size=args.batch_size,
                              shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=0)
    
    if rank == 0:
        print(f"\n[Distributed] World Size: {world_size}")
        print(f"[Distributed] Strategy: Local SGD + Model Averaging (BSP)")
        print(f"[Distributed] Sync Point: End of each epoch (All-Reduce)")
        print(f"[Distributed] Epochs: {args.epochs}, "
              f"Local Batch: {args.batch_size}, LR: {args.lr}")
        print(f"[Distributed] Samples/worker: {len(train_subset)}")
        print(f"[Distributed] Global batch size: {args.batch_size * world_size}")
    
    # All workers use same seed for identical init
    torch.manual_seed(42)
    model = LightCNN().to(device)
    
    if rank == 0:
        num_params = sum(p.numel() for p in model.parameters())
        print(f"[Distributed] Model parameters: {num_params:,}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, 
                          momentum=0.9, weight_decay=5e-4)
    
    process = psutil.Process(os.getpid())
    num_params = sum(p.numel() for p in model.parameters())
    
    epoch_losses = []
    epoch_accuracies = []
    epoch_times = []
    peak_mem = 0.0
    
    total_start = time.time()
    
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        num_batches = 0
        
        epoch_start = time.time()
        
        # === LOCAL SGD: Train on local shard ===
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            num_batches += 1
        
        # === ALL-REDUCE: Average model parameters across workers ===
        # Step 1: Each worker writes its parameters to its slot
        offset = rank * num_params
        idx = 0
        for p in model.parameters():
            flat = p.data.cpu().numpy().flatten()
            for j in range(len(flat)):
                shared_params[offset + idx] = flat[j]
                idx += 1
        
        # Step 2: Barrier — wait for all workers to write
        write_barriers[epoch].wait()
        
        # Step 3: Average parameters across all workers
        # Each worker computes the same average independently
        # (in real Ring All-Reduce, this is distributed)
        avg_offset = 0
        for p in model.parameters():
            numel = p.data.numel()
            avg = np.zeros(numel, dtype=np.float64)
            for w in range(world_size):
                w_offset = w * num_params + avg_offset
                for j in range(numel):
                    avg[j] += shared_params[w_offset + j]
            avg /= world_size
            p.data = torch.from_numpy(avg.reshape(p.data.shape)).float()
            avg_offset += numel
        
        # Step 4: Barrier — ensure all workers have read
        read_barriers[epoch].wait()
        
        epoch_time = time.time() - epoch_start
        avg_loss = running_loss / max(num_batches, 1)
        
        # Evaluate on rank 0
        accuracy = 0.0
        if rank == 0:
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
            accuracy = 100.0 * correct / total
        
        mem_mb = process.memory_info().rss / (1024 * 1024)
        peak_mem = max(peak_mem, mem_mb)
        epoch_losses.append(avg_loss)
        epoch_accuracies.append(accuracy)
        epoch_times.append(epoch_time)
        
        if rank == 0:
            print(f"  Epoch {epoch+1}/{args.epochs} | "
                  f"Loss: {avg_loss:.4f} | Acc: {accuracy:.2f}% | "
                  f"Time: {epoch_time:.2f}s | Mem/worker: {mem_mb:.1f} MB")
    
    total_time = time.time() - total_start
    
    if rank == 0:
        throughput = len(train_dataset) * args.epochs / total_time
        results = {
            'mode': 'distributed',
            'num_workers': world_size,
            'batch_size': args.batch_size,
            'global_batch_size': args.batch_size * world_size,
            'epochs': args.epochs,
            'lr': args.lr,
            'model_params': num_params,
            'epoch_losses': epoch_losses,
            'epoch_accuracies': epoch_accuracies,
            'epoch_times': epoch_times,
            'total_time': total_time,
            'peak_memory_mb': peak_mem,
            'final_accuracy': epoch_accuracies[-1],
            'throughput_samples_per_sec': throughput,
        }
        result_queue.put(results)
        print(f"\n[Distributed N={world_size}] Total Time: {total_time:.2f}s")
        print(f"[Distributed N={world_size}] Final Accuracy: "
              f"{epoch_accuracies[-1]:.2f}%")
        print(f"[Distributed N={world_size}] Throughput: "
              f"{throughput:.1f} samples/sec")
        print(f"[Distributed N={world_size}] Peak Memory/worker: "
              f"{peak_mem:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description='Distributed Training')
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--data_dir', type=str, default='./data')
    args = parser.parse_args()
    
    N = args.num_workers
    
    # Ensure CIFAR-10 is available
    print("[Main] Ensuring CIFAR-10 dataset is available...")
    torchvision.datasets.CIFAR10(root=args.data_dir, train=True, download=True)
    torchvision.datasets.CIFAR10(root=args.data_dir, train=False, download=True)
    
    # Count model parameters
    torch.manual_seed(42)
    temp_model = LightCNN()
    num_params = sum(p.numel() for p in temp_model.parameters())
    print(f"[Main] Model has {num_params:,} parameters")
    del temp_model
    
    # Shared memory: each worker gets num_params doubles
    shared_params = mp.Array('d', N * num_params)
    
    # Barriers for epoch-level synchronization
    write_barriers = [mp.Barrier(N) for _ in range(args.epochs)]
    read_barriers = [mp.Barrier(N) for _ in range(args.epochs)]
    
    result_queue = mp.Queue()
    
    # Spawn workers
    print(f"[Main] Spawning {N} worker processes...")
    processes = []
    for rank in range(N):
        p = mp.Process(
            target=worker_fn,
            args=(rank, N, args, shared_params,
                  write_barriers, read_barriers, result_queue)
        )
        processes.append(p)
        p.start()
    
    for p in processes:
        p.join()
    
    # Save results
    if not result_queue.empty():
        results = result_queue.get()
        output_file = f'results_distributed_n{N}.json'
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"[Main] Results saved to {output_file}")


if __name__ == '__main__':
    main()
