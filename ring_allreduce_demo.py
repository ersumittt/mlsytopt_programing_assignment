"""
ring_allreduce_demo.py — Manual Ring All-Reduce Algorithm Demonstration
=======================================================================
Part of [P2] Implementation for ML System Optimization Assignment.

Implements the Ring All-Reduce algorithm from scratch using Python
multiprocessing and shared memory to simulate inter-node communication.

Demonstrates the two phases:
    1. Scatter-Reduce: Each node accumulates partial sums
    2. All-Gather: Each node broadcasts its final chunk

Usage:
    python ring_allreduce_demo.py --num_workers 4
"""

import argparse
import multiprocessing as mp
import numpy as np
import time


def ring_allreduce_worker(rank, world_size, local_data, send_buffers, 
                          recv_buffers, barriers, result_holder):
    """
    Performs Ring All-Reduce on local_data array.
    
    Uses shared memory arrays (send_buffers/recv_buffers) and barriers
    to simulate inter-process communication in a ring topology.
    
    Ring topology: Node[i] sends to Node[(i+1)%N] 
                   and receives from Node[(i-1)%N]
    """
    N = world_size
    chunk_size = len(local_data) // N
    
    # Split local data into N chunks
    chunks = [local_data[i*chunk_size:(i+1)*chunk_size].copy() for i in range(N)]
    
    left  = (rank - 1) % N
    right = (rank + 1) % N
    
    
    # PHASE 1: SCATTER-REDUCE (N-1 steps)
    # After this phase, chunks[rank] contains the SUM of that chunk
    # across ALL nodes.
    for step in range(N - 1):
        send_idx = (rank - step) % N
        recv_idx = (rank - step - 1) % N
        
        # "Send" our chunk to the right neighbor's recv buffer
        # In real Ring All-Reduce, this would be an MPI_Send
        send_buffers[rank][:chunk_size] = chunks[send_idx]
        
        # Barrier: wait for all nodes to write their send buffers
        barriers[step * 2].wait()
        
        # "Receive" from left neighbor's send buffer
        received = np.array(send_buffers[left][:chunk_size])
        
        # Reduce: accumulate into our chunk
        chunks[recv_idx] += received
        
        # Barrier: ensure everyone has read before next step
        barriers[step * 2 + 1].wait()
        
        if rank == 0:
            print(f"  Scatter-Reduce Step {step+1}: "
                  f"Node 0 sent chunk[{send_idx}] -> Node {right}, "
                  f"received chunk[{recv_idx}] <- Node {left}")
    
    if rank == 0:
        print(f"\n  After Scatter-Reduce: Node 0 owns reduced chunk[0] = "
              f"{chunks[0][:4].tolist()}...")
    
    # PHASE 2: ALL-GATHER (N-1 steps)
    # Each node broadcasts its fully-reduced chunk to all other nodes.
    base_barrier_idx = 2 * (N - 1)
    
    for step in range(N - 1):
        send_idx = (rank - step + 1) % N
        recv_idx = (rank - step) % N
        
        # Send reduced chunk to right neighbor
        send_buffers[rank][:chunk_size] = chunks[send_idx]
        
        barriers[base_barrier_idx + step * 2].wait()
        
        # Receive from left neighbor (REPLACE, not accumulate)
        chunks[recv_idx] = np.array(send_buffers[left][:chunk_size])
        
        barriers[base_barrier_idx + step * 2 + 1].wait()
        
        if rank == 0:
            print(f"  All-Gather    Step {step+1}: "
                  f"Node 0 sent chunk[{send_idx}] -> Node {right}, "
                  f"received chunk[{recv_idx}] <- Node {left}")
    
    # Reconstruct full tensor
    result = np.concatenate(chunks)
    result_holder[rank][:len(result)] = result


def main():
    parser = argparse.ArgumentParser(description='Ring All-Reduce Demo')
    parser.add_argument('--num_workers', type=int, default=4)
    args = parser.parse_args()
    
    N = args.num_workers
    data_size = N * 4  # Must be divisible by N
    
    print("=" * 60)
    print(f"RING ALL-REDUCE DEMONSTRATION ({N} Nodes)")
    print("=" * 60)
    
    # Each node has a local gradient vector
    local_gradients = []
    for i in range(N):
        grad = np.full(data_size, float(i + 1), dtype=np.float64)
        local_gradients.append(grad)
        print(f"  Node {i} initial gradient: [{i+1}.0, {i+1}.0, ...] "
              f"(size={data_size})")
    
    expected_sum = sum(range(1, N + 1))
    expected_avg = expected_sum / N
    print(f"\nExpected sum per element: {expected_sum}")
    print(f"Expected average per element: {expected_avg:.2f}")
    
    # Shared memory for communication
    chunk_size = data_size // N
    send_buffers = [mp.Array('d', chunk_size) for _ in range(N)]
    result_holders = [mp.Array('d', data_size) for _ in range(N)]
    
    # We need 2*(N-1) barriers for scatter-reduce + 2*(N-1) for all-gather
    total_barriers = 4 * (N - 1)
    barriers = [mp.Barrier(N) for _ in range(total_barriers)]
    
    # Spawn workers
    print(f"\n{'='*60}")
    print(f"PHASE 1: SCATTER-REDUCE ({N-1} steps)")
    print(f"{'='*60}")
    
    start_time = time.time()
    processes = []
    for i in range(N):
        p = mp.Process(
            target=ring_allreduce_worker,
            args=(i, N, local_gradients[i], send_buffers, 
                  send_buffers, barriers, result_holders)
        )
        processes.append(p)
        p.start()
    
    for p in processes:
        p.join()
    
    elapsed = time.time() - start_time
    
    # Verify results
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    
    all_correct = True
    for i in range(N):
        result = np.array(result_holders[i][:data_size])
        avg = result / N
        is_correct = np.allclose(result, expected_sum)
        all_correct = all_correct and is_correct
        print(f"  Node {i}: sum={result[:4].tolist()}, "
              f"avg={avg[:4].tolist()} "
              f"{'[CORRECT]' if is_correct else '[INCORRECT]'}")
    
    print(f"\n  Overall Verification: "
          f"{'ALL CORRECT' if all_correct else 'ERRORS DETECTED'}")
    print(f"  Time elapsed: {elapsed:.4f}s")
    print(f"\n  Communication Analysis:")
    bytes_per_element = 8  # float64
    data_per_node = 2 * (N - 1) / N * data_size * bytes_per_element
    print(f"  Data sent per node: {data_per_node:.0f} bytes")
    print(f"  Approx 2*M = {2 * data_size * bytes_per_element} bytes")
    print(f"  Ratio: {data_per_node / (2 * data_size * bytes_per_element):.2f} "
          f"(approaches 1.0 as N grows)")
    print(f"  KEY: Communication cost is O(1) w.r.t. N — bandwidth optimal!")


if __name__ == '__main__':
    main()
