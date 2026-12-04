import copy
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
from tqdm import tqdm
import json

def run_training(DATASET_ROOT, SUBFOLDERS, model_save_path="person_id_resnet50.pth", class_map_path="person_id_class_mapping.json"):

    BATCH_SIZE = 32
    EPOCHS = 15
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = 0
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_PERCENT_OF_DATA = 1
    TRAIN_SPLIT = 0.8
    RANDOM_SEED = 42

    print("Device:", DEVICE)

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    class PersonDataset(Dataset):
        def __init__(self, root, subfolders, valid_ids=None, transform=None):
            self.samples = []
            self.transform = transform

            if valid_ids is None:
                detected = set()
                for sub in subfolders:
                    sub_path = os.path.join(root, sub)
                    if not os.path.exists(sub_path):
                        continue
                    for item in os.listdir(sub_path):
                        if item.isdigit():
                            detected.add(item)
                valid_ids = sorted(list(detected))

            self.valid_ids = valid_ids
            self.class_to_idx = {cid: idx for idx, cid in enumerate(valid_ids)}

            valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")

            for sub in subfolders:
                sub_path = os.path.join(root, sub)
                if not os.path.exists(sub_path):
                    print("Missing folder:", sub_path)
                    continue

                for cid in valid_ids:
                    cid_path = os.path.join(sub_path, cid)
                    if not os.path.exists(cid_path):
                        continue

                    for fname in os.listdir(cid_path):
                        if fname.lower().endswith(valid_ext):
                            full_path = os.path.join(cid_path, fname)
                            label = self.class_to_idx[cid]
                            self.samples.append((full_path, label))

            if len(self.samples) == 0:
                raise RuntimeError("No valid images found.")

            print("Detected IDs:", valid_ids)
            print("Total valid images found:", len(self.samples))

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            img_path, label = self.samples[idx]
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, label

    full_dataset = PersonDataset(
        root=DATASET_ROOT,
        subfolders=SUBFOLDERS,
        valid_ids=None,
        transform=train_transform
    )

    # Save class mapping
    with open(class_map_path, "w") as f:
        json.dump(full_dataset.class_to_idx, f)
    print(f"Saved class mapping to {class_map_path}")

    NUM_CLASSES = len(full_dataset.class_to_idx)
    print("Number of detected classes:", NUM_CLASSES)

    dataset_size = len(full_dataset)
    use_size = int(dataset_size * USE_PERCENT_OF_DATA)

    random.seed(RANDOM_SEED)
    all_indices = list(range(dataset_size))
    random.shuffle(all_indices)
    selected_indices = all_indices[:use_size]

    train_size = int(use_size * TRAIN_SPLIT)
    val_size = use_size - train_size

    train_indices = selected_indices[:train_size]
    val_indices = selected_indices[train_size:]

    # The validation subset gets its own copy of the dataset, so training keeps
    # the augmentation (train_transform) and validation does not (val_transform).
    val_source = copy.copy(full_dataset)
    val_source.transform = val_transform

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(val_source, val_indices)

    print("Training images:", train_size, "Validation images:", val_size)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    best_val_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = 100.0 * correct / total

        # validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = 100.0 * val_correct / val_total
        scheduler.step()

        print(f"Epoch {epoch+1} | Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"Saved new best model to {model_save_path}")

    print("Training complete")
