from torch.utils.data import Dataset
from PIL import Image
import os

class ModaNetDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, target_transform=None, max_samples=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = sorted(os.listdir(image_dir))
        if max_samples:
            self.images = self.images[:max_samples]
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        image = Image.open(os.path.join(self.image_dir, img_name)).convert("RGB")
        mask = Image.open(
            os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))
        )

        if self.transform:
            image = self.transform(image)
        
        if self.target_transform:
            mask = self.target_transform(mask)

        return image, mask
