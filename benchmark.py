"""
benchmark.py — Generate Comparison Plots from Training Results

Reads results_serial.json and results_distributed_n*.json files,
generates comparison plots for the assignment report.

Usage:
    python benchmark.py
"""

import json
import os
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import numpy as np


def load_results():
    """Load all result JSON files."""
    serial = None
    distributed = {}
    
    if os.path.exists('results_serial.json'):
        with open('results_serial.json') as f:
            serial = json.load(f)
        print(f"  Loaded serial results: {serial['total_time']:.1f}s, "
              f"acc={serial['final_accuracy']:.2f}%")
    
    for fname in sorted(os.listdir('.')):
        if fname.startswith('results_distributed_n') and fname.endswith('.json'):
            with open(fname) as f:
                data = json.load(f)
            n = data['num_workers']
            distributed[n] = data
            print(f"  Loaded distributed N={n}: {data['total_time']:.1f}s, "
                  f"acc={data['final_accuracy']:.2f}%")
    
    return serial, distributed


def generate_plots(serial, distributed):
    """Generate all comparison plots."""
    fig_dir = 'figures'
    os.makedirs(fig_dir, exist_ok=True)
    
    worker_counts = sorted(distributed.keys())
    
    # Color scheme
    colors = {'serial': '#2196F3', 'dist': '#FF5722', 'ideal': '#4CAF50'}
    plt.rcParams.update({'font.size': 11, 'figure.facecolor': 'white'})
    
    
    # Plot 1: Training Time Comparison
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    labels = ['Serial (N=1)'] + [f'Distributed (N={n})' for n in worker_counts]
    times = [serial['total_time']] + [distributed[n]['total_time'] for n in worker_counts]
    bar_colors = [colors['serial']] + [colors['dist']] * len(worker_counts)
    
    bars = ax.bar(labels, times, color=bar_colors, width=0.5, edgecolor='black', linewidth=0.5)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f'{t:.1f}s', ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Total Training Time (s)')
    ax.set_title('Training Time: Serial vs Distributed')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'training_time.png'), dpi=150)
    plt.close()
    print("  Saved training_time.png")
    
    
    # Plot 2: Speedup & Efficiency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ns = [1] + worker_counts
    speedups = [1.0] + [serial['total_time'] / distributed[n]['total_time'] for n in worker_counts]
    efficiencies = [1.0] + [speedups[i+1] / worker_counts[i] for i in range(len(worker_counts))]
    
    ax1.plot(ns, speedups, 'o-', color=colors['dist'], label='Actual', linewidth=2, markersize=8)
    ax1.plot(ns, ns, '--', color=colors['ideal'], label='Ideal (linear)', linewidth=1.5)
    ax1.set_xlabel('Number of Workers (N)')
    ax1.set_ylabel('Speedup (T₁/Tₙ)')
    ax1.set_title('Speedup vs Workers')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_xticks(ns)
    
    ax2.bar([str(n) for n in ns], [e * 100 for e in efficiencies],
            color=[colors['serial']] + [colors['dist']] * len(worker_counts),
            width=0.4, edgecolor='black', linewidth=0.5)
    ax2.axhline(y=100, color=colors['ideal'], linestyle='--', label='Ideal (100%)')
    ax2.set_xlabel('Number of Workers (N)')
    ax2.set_ylabel('Parallel Efficiency (%)')
    ax2.set_title('Parallel Efficiency')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'speedup_efficiency.png'), dpi=150)
    plt.close()
    print("  Saved speedup_efficiency.png")
    
    
    # Plot 3: Loss Curves
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    epochs = range(1, serial['epochs'] + 1)
    ax.plot(epochs, serial['epoch_losses'], 'o-', color=colors['serial'],
            label='Serial (N=1)', linewidth=2, markersize=8)
    for n in worker_counts:
        ax.plot(epochs, distributed[n]['epoch_losses'], 's-', color=colors['dist'],
                label=f'Distributed (N={n})', linewidth=2, markersize=8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss')
    ax.set_title('Loss Convergence: Serial vs Distributed')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'loss_curves.png'), dpi=150)
    plt.close()
    print("  Saved loss_curves.png")
    
    
    # Plot 4: Accuracy Curves
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(epochs, serial['epoch_accuracies'], 'o-', color=colors['serial'],
            label='Serial (N=1)', linewidth=2, markersize=8)
    for n in worker_counts:
        ax.plot(epochs, distributed[n]['epoch_accuracies'], 's-', color=colors['dist'],
                label=f'Distributed (N={n})', linewidth=2, markersize=8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Accuracy: Serial vs Distributed')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'accuracy_curves.png'), dpi=150)
    plt.close()
    print("  Saved accuracy_curves.png")
    
    
    # Plot 5: Throughput Comparison  
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    labels = ['Serial (N=1)'] + [f'Distributed (N={n})' for n in worker_counts]
    throughputs = [serial['throughput_samples_per_sec']] + \
                  [distributed[n]['throughput_samples_per_sec'] for n in worker_counts]
    bar_colors = [colors['serial']] + [colors['dist']] * len(worker_counts)
    
    bars = ax.bar(labels, throughputs, color=bar_colors, width=0.5, 
                  edgecolor='black', linewidth=0.5)
    for bar, t in zip(bars, throughputs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f'{t:.0f}', ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Throughput (samples/sec)')
    ax.set_title('Training Throughput Comparison')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'throughput.png'), dpi=150)
    plt.close()
    print("  Saved throughput.png")
    
    
    # Plot 6: Epoch Time Breakdown
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    x = np.arange(serial['epochs'])
    width = 0.3
    ax.bar(x - width/2, serial['epoch_times'], width, color=colors['serial'],
           label='Serial (N=1)', edgecolor='black', linewidth=0.5)
    for i, n in enumerate(worker_counts):
        ax.bar(x + width/2 + i*width, distributed[n]['epoch_times'], width,
               color=colors['dist'], label=f'Distributed (N={n})',
               edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Time (seconds)')
    ax.set_title('Per-Epoch Training Time')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Epoch {i+1}' for i in range(serial['epochs'])])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'epoch_times.png'), dpi=150)
    plt.close()
    print("  Saved epoch_times.png")
    
    return fig_dir


def print_summary(serial, distributed):
    """Print comparison summary table."""
    print(f"\n{'='*70}")
    print(f"BENCHMARK SUMMARY")
    print(f"{'='*70}")
    print(f"{'Config':<25} {'Time(s)':<10} {'Acc(%)':<10} {'Throughput':<15} {'Speedup':<10}")
    print(f"{'-'*70}")
    
    print(f"{'Serial (N=1)':<25} "
          f"{serial['total_time']:<10.1f} "
          f"{serial['final_accuracy']:<10.2f} "
          f"{serial['throughput_samples_per_sec']:<15.1f} "
          f"{'1.00x':<10}")
    
    for n in sorted(distributed.keys()):
        d = distributed[n]
        speedup = serial['total_time'] / d['total_time']
        efficiency = speedup / n * 100
        print(f"{f'Distributed (N={n})':<25} "
              f"{d['total_time']:<10.1f} "
              f"{d['final_accuracy']:<10.2f} "
              f"{d['throughput_samples_per_sec']:<15.1f} "
              f"{speedup:<10.2f}x")
    
    print(f"{'='*70}")


def main():
    print("Loading results...")
    serial, distributed = load_results()
    
    if serial is None:
        print("ERROR: results_serial.json not found. Run train_serial.py first.")
        return
    if not distributed:
        print("ERROR: No distributed results found. Run train_distributed.py first.")
        return
    
    print("\nGenerating plots...")
    fig_dir = generate_plots(serial, distributed)
    
    print_summary(serial, distributed)
    
    print(f"\nAll plots saved to '{fig_dir}/' directory.")


if __name__ == '__main__':
    main()
