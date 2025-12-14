"""
GPU Utilities for Financial News Interpreter

Provides GPU detection, configuration, and diagnostics for PyTorch.
Optimized for RTX 5090 with PyTorch 2.9.1+.

Author: Adam Sorenson
Date: December 2025
"""

import torch
from typing import Dict, Optional, Tuple


def get_device(prefer_gpu: bool = True) -> torch.device:
    """
    Get the best available device for PyTorch operations.

    Args:
        prefer_gpu: If True, use GPU if available. If False, force CPU.

    Returns:
        torch.device: The selected device (cuda or cpu)
    """
    if prefer_gpu and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def get_gpu_info() -> Dict:
    """
    Get detailed information about available GPU(s).

    Returns:
        Dict with GPU information or CPU fallback info
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': None,
        'cudnn_version': None,
        'device_count': 0,
        'devices': [],
        'current_device': None,
        'pytorch_version': torch.__version__,
    }

    if torch.cuda.is_available():
        info['cuda_version'] = torch.version.cuda
        info['cudnn_version'] = torch.backends.cudnn.version()
        info['device_count'] = torch.cuda.device_count()
        info['current_device'] = torch.cuda.current_device()

        for i in range(torch.cuda.device_count()):
            device_props = torch.cuda.get_device_properties(i)
            info['devices'].append({
                'id': i,
                'name': device_props.name,
                'total_memory_gb': device_props.total_memory / (1024**3),
                'compute_capability': f"{device_props.major}.{device_props.minor}",
                'multi_processor_count': device_props.multi_processor_count,
            })

    return info


def configure_gpu(device_id: int = 0, enable_tf32: bool = True,
                  enable_cudnn_benchmark: bool = True) -> torch.device:
    """
    Configure GPU settings for optimal performance.

    Args:
        device_id: Which GPU to use (default 0)
        enable_tf32: Enable TF32 for faster computation on Ampere+ GPUs
        enable_cudnn_benchmark: Enable cuDNN auto-tuner for faster convolutions

    Returns:
        torch.device: The configured device
    """
    if not torch.cuda.is_available():
        print("CUDA not available. Using CPU.")
        return torch.device('cpu')

    # Set the device
    torch.cuda.set_device(device_id)
    device = torch.device(f'cuda:{device_id}')

    # Enable TF32 for Ampere and newer GPUs (RTX 30xx, 40xx, 50xx)
    # This provides ~3x speedup with minimal precision loss
    if enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Enable cuDNN benchmark mode
    # This auto-tunes algorithms for your specific GPU and input sizes
    if enable_cudnn_benchmark:
        torch.backends.cudnn.benchmark = True

    return device


def print_gpu_status():
    """Print a formatted GPU status report."""
    info = get_gpu_info()

    print("=" * 60)
    print("GPU STATUS REPORT")
    print("=" * 60)
    print(f"PyTorch Version: {info['pytorch_version']}")
    print(f"CUDA Available:  {info['cuda_available']}")

    if info['cuda_available']:
        print(f"CUDA Version:    {info['cuda_version']}")
        print(f"cuDNN Version:   {info['cudnn_version']}")
        print(f"GPU Count:       {info['device_count']}")
        print("-" * 60)

        for device in info['devices']:
            print(f"\nGPU {device['id']}: {device['name']}")
            print(f"  Memory:           {device['total_memory_gb']:.1f} GB")
            print(f"  Compute Cap:      {device['compute_capability']}")
            print(f"  Multiprocessors:  {device['multi_processor_count']}")

        # Show current settings
        print("-" * 60)
        print("Current Settings:")
        print(f"  TF32 (matmul):    {torch.backends.cuda.matmul.allow_tf32}")
        print(f"  TF32 (cuDNN):     {torch.backends.cudnn.allow_tf32}")
        print(f"  cuDNN Benchmark:  {torch.backends.cudnn.benchmark}")
    else:
        print("-" * 60)
        print("No GPU detected. Running on CPU.")
        print("\nTo enable GPU support, install PyTorch with CUDA:")
        print("  uv pip install torch --index-url https://download.pytorch.org/whl/cu126")

    print("=" * 60)


def test_gpu_performance(size: int = 4096, iterations: int = 100) -> Optional[Dict]:
    """
    Run a simple GPU performance test.

    Args:
        size: Matrix size for the test
        iterations: Number of iterations to run

    Returns:
        Dict with performance metrics, or None if no GPU
    """
    if not torch.cuda.is_available():
        print("No GPU available for testing.")
        return None

    import time

    device = torch.device('cuda')

    # Warm up
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    torch.matmul(a, b)
    torch.cuda.synchronize()

    # Benchmark
    start = time.perf_counter()
    for _ in range(iterations):
        c = torch.matmul(a, b)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    # Calculate TFLOPS
    flops_per_matmul = 2 * size * size * size
    total_flops = flops_per_matmul * iterations
    tflops = total_flops / elapsed / 1e12

    results = {
        'matrix_size': size,
        'iterations': iterations,
        'total_time_sec': elapsed,
        'time_per_op_ms': (elapsed / iterations) * 1000,
        'tflops': tflops,
    }

    print(f"\nGPU Performance Test:")
    print(f"  Matrix size:    {size}x{size}")
    print(f"  Iterations:     {iterations}")
    print(f"  Total time:     {elapsed:.2f} sec")
    print(f"  Time per op:    {results['time_per_op_ms']:.2f} ms")
    print(f"  Performance:    {tflops:.1f} TFLOPS")

    return results


def get_memory_usage() -> Optional[Dict]:
    """
    Get current GPU memory usage.

    Returns:
        Dict with memory info, or None if no GPU
    """
    if not torch.cuda.is_available():
        return None

    return {
        'allocated_gb': torch.cuda.memory_allocated() / (1024**3),
        'reserved_gb': torch.cuda.memory_reserved() / (1024**3),
        'max_allocated_gb': torch.cuda.max_memory_allocated() / (1024**3),
    }


def clear_gpu_memory():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print("GPU memory cache cleared.")


# Run diagnostics if executed directly
if __name__ == "__main__":
    print_gpu_status()

    if torch.cuda.is_available():
        print("\nRunning performance test...")
        test_gpu_performance()
