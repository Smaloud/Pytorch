# 1. Training Transforms - with Data Augmentation
import torchvision.transforms as transforms
import os
from torch.utils.data import Dataset
import scipy.io
from PIL import Image
import matplotlib.pyplot as plt


train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
]   )

# 2. Tracking Errors - Custom Callback
class RobustFlowerDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, 'jpg')
        self.transform = transform

        labels_mat = scipy.io.loadmat(os.path.join(root_dir, 'labels.mat'))
        self.labels = labels_mat['labels'][0] - 1  # Convert to 0-based indexing

        self.error_log = []

    def __getitem__(self, idx):
        """Load image with error handling."""
        try:
            # Normal loading code
            img_name = f'img_{idx + 1:05d}.jpg'
            img_path = os.path.join(self.img_dir, img_name)
            image = Image.open(img_path)

            # check for corruption
            image.verify()  # Verify that it is, in fact an image
            image = Image.open(img_path)  # Reopen after verify

            # Skip corrupted images
            if image.size[0] < 32 or image.size[1] < 32:
                raise ValueError(f"Image too small: {img_name}")
            
            # Convert grayscale to RGB
            if image.mode != 'RGB':
                image = image.convert('RGB')
        
        except Exception as e:
            # log the issue instead of crashing
            self.error_log.append({
                'index': idx,
                'error': str(e),
                'path': img_path if 'img_path' in locals() else 'N/A'
            })

            print(f"Warning: Skipping corrupted image at index {idx}: {e}")
            # try the next image
            next_idx = (idx + 1) % len(self)
            return self.__getitem__(next_idx)
        
    # Error Summary Method
    def get_error_summary(self):
        """Review what went wrong after training."""
        if not self.error_log:
            return "No errors logged."
        else:
            print(f"\nEncountered {len(self.error_log)} errors during data loading:")
            for error in self.error_log[0:5]:  # Show first 5 errors
                print(f"Index: {error['index']}, Path: {error['path']}, Error: {error['error']}")
            if len(self.error_log) > 5:
                print(f"... and {len(self.error_log) - 5} more errors.")

    # Visualization Method
    def visualize_augmentations(dataset, idx=0, num_version=8):
        """See what augmentation actually does to your images."""
        fig, axes = plt.subplots(1, num_version, figsize=(20, 5))
        axes = axes.flatten()

        for i in range(num_version):
            img, label = dataset[idx]

            img = denormalize(img)

            axes[i].imshow(img.permute(1, 2, 0))
            axes[i].set_title(f'Version: {i+1}')
            axes[i].axis('off')

        plt.suptitle(f'Augmentations for Image Index: {idx}, Label: {label}')
        plt.tight_layout()
        plt.show()

# Data Tracking
class MonitoredDataset(RobustFlowerDataset):
    def __init__(self, root_dir, transform=None):
        super().__init__(root_dir, transform)
        self.load_times = []

    def __getitem__(self, idx):
        import time
        start_time = time.time()

        # track how often each image is accessed
        self.access_count[idx] = self.access_count.get(idx, 0) + 1

        # Load image using parent class method (with error handling)
        result = super().__getitem__(idx)

        # Track how long it took
        load_time = time.time() - start_time
        self.load_times.append(load_time)

        # Warn if slow
        if load_time > 1.0 :
            print(f"Warning: Slow load time for index {idx}: {load_time:.2f} seconds")

        return result 