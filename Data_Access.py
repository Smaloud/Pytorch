import torch
import torch.nn as nn
import torch.optim as optim
import os
import scipy.io
from PIL import Image
from torch.utils.data import Dataset

# 1. Download Function
def download_dataset():
    """Download the Oxford 102 Flowers Dataset."""
    image_url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
    labels_url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat"
    
    os.makedirs("flowers_data", exist_ok=True)

# 2. The __init__ method the lazy loading of labels from the .mat file
class OxfordFlowersDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, "jpg")

        lables_mat = scipy.io.loadmat(os.path.join(root_dir, 'imagelabels.mat'))

        self.labels = lables_mat['labels'][0] - 1  # Convert to zero-based indexing
        print(len(self.labels))

# 3. The __len__ method
    def __len__(self):
        return len(self.labels)

# 4. The __getitem__ method
    def __getitem__(self, idx):
        img_name = f'image_{idx + 1:05d}.jpg'
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path)
        label = self.labels[idx]

        return image, label