import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        
        # First Convolutional Layer
        self.conv1 = nn.Conv2d(
            in_channels=3,      # Input channels (e.g., RGB image has 3 channels)
            out_channels=32,    # Number of filters
            kernel_size=3,      # Size of the convolutional kernel (3x3)
            stride=1,           # Stride of the convolution
            padding=1           # Padding to maintain spatial dimensions
        )
        self.relu1 = nn.ReLU()  # Activation function
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # Max Pooling

        # Second Convolutional Layer
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Flattening Layer
        self.flatten = nn.Flatten()

        # Fully Connected Layer
        self.fc1 = nn.Linear(64 * 8 * 8, 128)  # Assuming input images are 32x32
