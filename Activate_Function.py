# 1. importing Libraries
import torch
import torch.nn as nn
import torch.optim as optim

# 2. Preparing Data
distance = torch.tensor([[1.0],[2.0], [3.0], [4.0]],dtype=torch.float32)
times = torch.tensor([[6.96], [12.11], [16.77],[22.21]],dtype=torch.float32)

#3. Creating Model
model = nn.Sequential(
    nn.Linear(1,3),
    nn.ReLU(),
    nn.Linear(3,1)
)

# 4. Defining Loss Function and Optimizer
loss_function = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 5. Training the Model
for epoch in range(500):
    # reset gradients
    optimizer.zero_grad()
    # make predictions
    outputs = model(distance)
    # calculate loss
    loss = loss_function(outputs, times)
    # backpropagation
    loss.backward()
    # update weights
    optimizer.step()

# evaluate the model
with torch.no_grad():
    test_distance = torch.tensor([[25.0]], dtype=torch.float32)
    predicted_time = model(test_distance)
    print(f"Predicted time for distance 25.0: {predicted_time.item():.2f} minutes")

