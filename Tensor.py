import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# 1. Tensor Shapes
distance = torch.tensor([[1.0],[2.0], [3.0], [4.0]],dtype=torch.float32)
print("Distance Tensor Shape:", distance.shape)  # Output: torch.Size([4, 1])

# 2. Tensor Data Types
float_tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
int_tensor = torch.tensor([1, 2, 3], dtype=torch.int32)
print("Float Tensor Dtype:", float_tensor.dtype)  # Output: torch.float32
print("Int Tensor Dtype:", int_tensor.dtype)      # Output: torch.int32
mixed_tensor = torch.tensor([1, 2.0, 3], dtype=torch.float32)
print("Mixed Tensor:", mixed_tensor)  # Output: tensor([1., 2., 3.])

# 3. creating Tensors
my_data = [[1, 2], [3, 4]]
tensor_from_data = torch.tensor(my_data)

numpy_array = np.array(my_data)
tensor_from_numpy = torch.from_numpy(numpy_array)

zeros = torch.zeros((2, 3))
ones = torch.ones((2, 3))
random_tensor = torch.rand((2, 3))

# 4. reshaping Tensors
single_distance = torch.tensor(25.0)
with_batch = single_distance.unsqueeze(0)
ready_for_model = with_batch.unsqueeze(1)
print("Original Tensor:", single_distance)  # Output: tensor(25.)
print("After Unsqueeze (Batch):", with_batch)  # Output: tensor([25.])
print("After Unsqueeze (Model):", ready_for_model)  # Output: tensor([[25.]])

squeezed = ready_for_model.squeeze()
print("After Squeeze:", squeezed)  # Output: tensor(25.)

# 5. Indexing and Slicing Tensors
predictions = torch.tensor([[6.5], [12.0], [16.5], [22.0]], dtype=torch.float32)

first = predictions[0]
print("First Prediction:", first)  # Output: tensor([6.5])
first_two = predictions[0:2]    

value = predictions[0].item()
print("Value of First Prediction:", value)  # Output: 6.5

