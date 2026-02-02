# PyTorch GPU Training Breakdown (CPU vs H2D vs Compute)

This repository demonstrates a **fine-grained timing breakdown** of a PyTorch
training loop on GPU, separating:

- CPU data loading / waiting
- Host-to-Device (H2D) transfer (PCIe)
- GPU forward + backward compute
- GPU optimizer update

The goal is to **understand performance bottlenecks** in GPU training pipelines.

## What this project shows
- How `torch.cuda.synchronize()` affects accurate timing
- Impact of batch size and data loading on GPU utilization
- Clear separation of CPU-bound vs GPU-bound phases

## Model & Dataset
- Model: Simple CNN
- Dataset: CIFAR-10 (RGB, normalized)
- Framework: PyTorch

## Requirements
- Python 3.9+
- PyTorch with CUDA support
- torchvision

## Run
```bash
python train.py
