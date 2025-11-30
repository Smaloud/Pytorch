import torch
import torch.nn as nn

print(model)

print(model.parameters())

# How many parameters does your model have?
for param in model.parameters():
    print(param.shape)

# Total number of parameters
total_params = sum(param.numel() for param in model.parameters())
print(f"Total number of parameters: {total_params}")

# How can you see inside each layer?
for name, layer in model.named_parameters():
    print(f"{name}: {layer.shape}")

# Methods for exploring inside nested blocks
for name, module in model.named_children():
    print(f"{name}: {module}")

for name, module in model.named_modules():
    if name:
        print(name) 

# What happens when something goes wrong?
print(model.fc1.weight.shape)

for name, param in model.named_parameters():
    if 'fc1.weight' in name:
        print(f"{name}: {param.shape}")

