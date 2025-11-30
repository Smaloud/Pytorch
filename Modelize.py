import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, use_batchnorm=True):
        super(ConvBlock, self).__init__()
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.conv_block = nn.Sequential(*layers)
    def forward(self, x):
        return self.conv_block(x)

def __init__(self):
    super().__init__()

    self.features = nn.Sequential(
        ConvBlock(3, 64, kernel_size=3, stride=1, padding=1),
        ConvBlock(64, 128, kernel_size=3, stride=1, padding=1)
    )

    self.classifier = nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(128, 10)  # Assuming 10 output classes
    )

    def forward(self, x):
        return self.conv_block(x)