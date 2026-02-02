"""
Created on second of February 2026 for GPU computing project.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time

# 1 - Simple CNN Model Definition
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),  # CIFAR10: 32x32 -> pool -> 16x16 -> pool -> 8x8
            nn.ReLU(inplace=True),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# 2 - Main Block
if __name__ == "__main__":
    # Configuration
    use_multiple_gpus = False  # Set to True to use multiple GPUs
    device_ids = [0, 1]        # GPU IDs if multiple GPUs are enabled

    BATCH_SIZE = 1024
    NUM_WORKERS = 0
    num_epochs = 1

    # CIFAR-10 RGB normalization
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std  = (0.2470, 0.2435, 0.2616)

    # Data Preparation (RGB)
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std)
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std)
    ])

    train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
    test_dataset  = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if use_multiple_gpus and torch.cuda.device_count() > 1:
        print(f"Using multiple GPUs: {device_ids}")
    else:
        print(f"Using device: {device}")

    # Model, Loss, Optimizer
    model = SimpleCNN()
    if use_multiple_gpus and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model, device_ids=device_ids)

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"Starting Training..., Batch Size: {BATCH_SIZE}, Num Workers: {NUM_WORKERS}\n")

    # =========================
    # TRAINING LOOP (exact style)
    # =========================
    for epoch in range(num_epochs):
        model.train()

        # If running on CPU, CUDA sync calls would crash; guard them
        if device.type == "cuda":
            torch.cuda.synchronize()
        last_batch_end = time.time()
        total_time = 0.0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            # A. VERI BEKLEME (CPU)
            t_data_wait = time.time() - last_batch_end

            # B. SCATTER (Transfer)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_scatter = time.time() - t0

            # C. COMPUTE (Forward + Backward)
            t1 = time.time()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_forward_backward = time.time() - t1

            # D. OPTIMIZER
            t2 = time.time()
            optimizer.step()
            optimizer.zero_grad()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_optimizer = time.time() - t2

            last_batch_end = time.time()

            total_time = total_time + t_optimizer + t_forward_backward + t_scatter + t_data_wait

            if batch_idx < 5:
                print(f"Batch {batch_idx+1}:")
                print(f"  [CPU] Data Wait:      {1000*t_data_wait:8.2f} ms")
                print(f"  [H2D] Scatter (PCIe): {1000*t_scatter:8.2f} ms")
                print(f"  [GPU] Forward+Back:   {1000*t_forward_backward:8.2f} ms")
                print(f"  [GPU] Update:         {1000*t_optimizer:8.2f} ms")
                print("-" * 50)

        print(f"Epoch [{epoch+1}/{num_epochs}] summed batch components: {total_time:.2f} seconds.\n")

    print("Training Finished.")

    # Save model (handle DataParallel)
    state_dict = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save(state_dict, "simple_cnn.pth")

    # Test
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            outputs = model(data)
            predicted = outputs.argmax(dim=1)

            total += target.size(0)
            correct += (predicted == target).sum().item()

    print(f"Accuracy of the model on the test images: {100 * correct / total:.2f}%")
