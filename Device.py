import torch
import torch.nn as nn
import torch.optim as optim 

# 1. Devices
torch.cuda.is_available()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Model to Device
model = MyModel().to(device)

# 3. Training Loop with Device
for inputs, targets in dataloader:
    inputs = inputs.to(device)
    targets = targets.to(device)

# 4. Check the Device
print(inputs.device)
print(next(model.parameters()).device)

# 5. .to(device) for Tensors
x.to(device)
x = x.to(device)

# 6. Training Loop
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MyModel().to(device)
optimizer = optim.Adam(model.parameters())
loss_function = nn.CrossEntropyLoss()

for inputs, targets in dataloader:
    inputs = inputs.to(device)
    targets = targets.to(device)

    optimizer.zero_grad()
    outputs = model(inputs)
    loss = loss_function(outputs, targets)
    loss.backward()
    optimizer.step()