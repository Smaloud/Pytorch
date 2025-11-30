from torch.utils.data import Dataset

# 1. dataset
Dataset = OxfordFlowersDataset(root_dir='flowers_data', transform=transform)

# 2. Split into train/val/test: 70/15/15
train_size = int(0.7 * len(Dataset))
val_size = int(0.15 * len(Dataset))
test_size = len(Dataset) - train_size - val_size

train_size, val_size, test_size = random_split(Dataset, [train_size, val_size, test_size])

# 3. create dataloaders with appropriate settings
train_loader = torch.utils.data.DataLoader(train_size, batch_size=32, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_size, batch_size=32, shuffle=False)
test_loader = torch.utils.data.DataLoader(test_size, batch_size=32, shuffle=False)

# 4. Verify everything is working
print(f'Number of training batches: {len(train_loader)}')
print(f'Number of validation batches: {len(val_loader)}')
print(f'Number of test batches: {len(test_loader)}')

# 5. quick look at a batch
for name, loader in [('Train', train_loader), ('Validation', val_loader), ('Test', test_loader)]:
    images, labels = next(iter(loader))
    print(f'{name} batch - images shape: {images.shape}, labels shape: {labels.shape}')
    break
