import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# 1. Transfroms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((mean,), (std,))
])

# 2. Dataset
dataset = SomeDataset("data_path", train = True, download = True, transform=transform)

# 3. DataLoader
datalaod = DataLoader(dataset, batch_size = 32, shuffle = True)

# 4. Training
for batch_idx, (data, lables) in enumerate(dataloader):
    # training code here
    pass
