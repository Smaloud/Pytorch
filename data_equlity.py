import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# 1. Create the dataset
Dataset = OxfordFlowersDataset(root_dir='flowers_data')
dataloader = torch.utils.data.DataLoader(Dataset, batch_size=4, shuffle=True)

# try to get one batch
for images, labels in dataloader:
    print(f'Batch shape: {images.shape}')
    break

# 2. Checking Images Sizes
for i in range(4):
    img,_ = Dataset[i]
    print(f'Image {i} size: {img.size}, Label: {label}')

# 3. Changing Image Size
transform = transforms.Resize((128, 128))

# Second attempt - resize the shorter edge to 128, then crop a square form the center:
transform2 = transforms.Compose([
    transforms.Resize(128),
    transforms.CenterCrop(128)
])

# check the transformations
img, _ = Dataset[0]
resized = transforms.Resize((128, 128))(img)
print(f'Resized Image size: {resized.size}')
center_cropped = transform2(img)
print(f'Center Cropped Image size: {center_cropped.size}')

# 4. To Tensor Transformation
print(f"Image size: PIL {img.size}")

img_tensor = transforms.ToTensor()(img)
print(f"Image size: Tensor {img_tensor.size()}")

print(img_tensor[:, 0:2, 0:2])  # Print a small patch of the tensor

# 5. Normalization
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.CenterCrop(128),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 6. Transform Pipeline
class OxfordFlowersDatasetTransformed(Dataset):
    def __init__(self, root_dir, transform=None):
        super().__init__(root_dir)
        self.transform = transform

    def __getitem__(self, idx):
        img, label = super().__getitem__(idx)
        if self.transform:
            img = self.transform(img)
        return img, label

# Create transformed dataset
TransformedDataset = OxfordFlowersDatasetTransformed(root_dir='flowers_data', transform=transform)

# 7. Batching
dataloader = torch.utils.data.DataLoader(TransformedDataset, batch_size=4, shuffle=True)
for images, labels in dataloader:
    print(f'Batch shape: {images.shape}')
    print(f'Labels: {labels}')
    break

# 8. Quick Debugging Tip
img, label = Dataset[0]
print(f"Shape before transform: {img.size}")
print(f"Type before transform: {type(img)}")
print(f"Range before transform: {img.getextrema()}")

raw_dataset = OxfordFlowersDataset(root_dir='flowers_data',transform=None)
img, label = raw_dataset[0]

img = transforms.Resize(128)(img)
print(f"Shape after resize: {img.size}")
img = transforms.CenterCrop(128)(img)
print(f"Shape after center crop: {img.size}")
img = transforms.ToTensor()(img)
print(f"After ToTensor shape: {img.size}, type: {type(img)}, range: ({img.min().item()}, {img.max().item()})")