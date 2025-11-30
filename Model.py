import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# 1. Model Building
class ExampleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(1,3)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(3,1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x
model = ExampleModel()
output = model(torch.tensor([[1.0]], dtype=torch.float32))

# 2. Training Setup
loss_function = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)  

# 3. Training Loop
for epoch in range(500):
    optimizer.zero_grad()
    outputs = model(x_train)
    loss = loss_function(outputs, y_train)
    loss.backward()
    optimizer.step()

# 4. Model Evaluation
model.eval()
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    print(f'Accuracy of the model on the test images: {100 * correct / total} %')

model.train()