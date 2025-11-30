import torch
import torch.nn as nn

# Basic convolutional_layer
conv_layer = nn.Conv2d(
    in_channels=1,      # Number of input channels (e.g., grayscale image has 1 channel)
    out_channels=32,    # Number of filters in the convolutional layer
    kernel_size=3,      # Size of the convolutional kernel (3x3)
    stride=1,           # Stride of the convolution
    padding=1           # Padding added to all four sides of the input
)