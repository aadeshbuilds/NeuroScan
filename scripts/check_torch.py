import torch
import torch.nn as nn

print(f"Torch Verison: {torch.__version__}")
print(f"MPS Built: {torch.backends.mps.is_built()}")
print("MPS available:", torch.backends.mps.is_available())

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using Device: {device}")

#fake MRI Batch 
x = torch.randn(1, 4, 16, 16, 16)
print(f"Input Shape: {x.shape}")

conv = nn.Conv3d(
    in_channels = 4,
    out_channels = 8,
    kernel_size = 3,
    padding = 1
)

y_cpu = conv(x)
print(f"CPU output shape: {y_cpu.shape}")

y_dev = conv.to(device)(x.to(device))
print("device output shape:", y_dev.shape)

max_diff = (y_cpu - y_dev.cpu()).abs().max().item()
print("max abs diff cpu vs device:", max_diff)
