import torch
import torch.nn as nn
import deepspeed
import argparse
import time
from torch.utils.data import Dataset, DataLoader

# Define a simple large model to simulate workload
class SimpleLargeModel(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=4096, output_dim=10):
        super(SimpleLargeModel, self).__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.relu(x)
        x = self.layer3(x)
        return x

# Synthetic Dataset
class SyntheticDataset(Dataset):
    def __init__(self, size=10000, input_dim=1024):
        self.size = size
        self.input_dim = input_dim
        self.data = torch.randn(size, input_dim)
        self.targets = torch.randint(0, 10, (size,))

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]

def add_argument():
    parser = argparse.ArgumentParser(description='DeepSpeed ZeRO-2 Example')
    parser.add_argument('--local_rank', type=int, default=-1,
                        help='local rank passed from distributed launcher')
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()
    return args

def train():
    args = add_argument()
    
    # Initialize DeepSpeed
    # This will handle distributed setup automatically
    model_hidden_dim = 4096
    model = SimpleLargeModel(hidden_dim=model_hidden_dim)
    
    # Define dataset
    train_dataset = SyntheticDataset()
    
    # Initialize DeepSpeed Engine
    # model_engine is the wrapped model that handles ZeRO
    # optimizer is the wrapped optimizer
    model_engine, optimizer, trainloader, _ = deepspeed.initialize(
        args=args,
        model=model,
        model_parameters=model.parameters(),
        training_data=train_dataset
    )

    # Training Loop
    start_time = time.time()
    
    for epoch in range(1): # Run 1 epoch for demonstration
        running_loss = 0.0
        for i, data in enumerate(trainloader):
            inputs, labels = data
            
            # Move data to GPU is handled by DeepSpeed if available, 
            # but explicit conversion helps clarity
            if torch.cuda.is_available():
                inputs = inputs.to(model_engine.local_rank)
                labels = labels.to(model_engine.local_rank)
            
            # Forward pass
            outputs = model_engine(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            
            # Backward pass
            model_engine.backward(loss)
            
            # Optimizer step
            model_engine.step()
            
            running_loss += loss.item()
            
            if i % 10 == 0 and model_engine.local_rank == 0:
                print(f"Epoch {epoch}, Batch {i}, Loss: {loss.item():.4f}")

    end_time = time.time()
    
    if model_engine.local_rank == 0:
        print(f"Training completed in {end_time - start_time:.2f} seconds")
        print(f"Peak Memory Usage: {torch.cuda.max_memory_allocated() / 1024**2:.2f} MB" if torch.cuda.is_available() else "Memory: N/A (CPU)")

if __name__ == "__main__":
    train()
