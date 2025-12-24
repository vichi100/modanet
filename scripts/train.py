import torch
import os
from torchvision.models.segmentation import deeplabv3_resnet50
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import ModaNetDataset
from tqdm import tqdm

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
print(f"Using device: {DEVICE}")
NUM_CLASSES = 14  # background + 13 ModaNet classes

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
])

# Determine project root (parent of 'scripts' dir)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.dirname(SCRIPT_DIR)

# Masks need nearest neighbor interpolation to preserve class labels
target_transform = transforms.Compose([
    transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.NEAREST),
    # Convert PIL directly to tensor (preserves int values), then to Long for loss
    transforms.PILToTensor(),
    # Remove channel dim (1,H,W) -> (H,W) for CrossEntropyLoss
    transforms.Lambda(lambda x: x.squeeze(0)), 
])

train_ds = ModaNetDataset(
    os.path.join(DATA_ROOT, "images"),
    os.path.join(DATA_ROOT, "masks"),
    transform=transform,
    target_transform=target_transform
)

train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, drop_last=True, num_workers=24, pin_memory=True)

model = deeplabv3_resnet50(num_classes=NUM_CLASSES)
model.to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = torch.nn.CrossEntropyLoss()

scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))

model.train()
for epoch in range(20):
    total_loss = 0
    train_loader_tqdm = tqdm(train_loader, desc=f"Epoch {epoch}", unit="batch")
    for images, masks in train_loader_tqdm:
        images = images.to(DEVICE)
        masks = masks.long().to(DEVICE)

        optimizer.zero_grad()
        
        with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
            outputs = model(images)["out"]
            loss = criterion(outputs, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        train_loader_tqdm.set_postfix(loss=loss.item())

    print(f"Epoch {epoch}: Avg Loss={total_loss/len(train_loader):.4f}")

torch.save(model.state_dict(), "deeplabv3_modanet.pth")
