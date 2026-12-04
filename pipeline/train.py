import copy
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms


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
                print(f"  Warning: Missing folder: {sub_path}")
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

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def run_training(
    DATASET_ROOT,
    SUBFOLDERS,
    model_save_path="person_id_resnet50.pth",
    class_map_path="person_id_class_mapping.json",
    logger=None,
):
    # Use print if no logger provided
    if logger is None:
        logger = print

    BATCH_SIZE = 128
    EPOCHS = 15
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = 0
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_PERCENT_OF_DATA = 1
    TRAIN_SPLIT = 0.8
    RANDOM_SEED = 42

    logger(f"=== Starting Training Pipeline ===")
    logger(f"Dataset root: {DATASET_ROOT}")
    logger(f"Subfolders: {SUBFOLDERS}")
    logger(f"Device: {DEVICE}")
    logger(f"Batch size: {BATCH_SIZE}")
    logger(f"Epochs: {EPOCHS}")
    logger(f"Learning rate: {LR}")

    train_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    logger(f"Loading dataset...")
    full_dataset = PersonDataset(
        root=DATASET_ROOT,
        subfolders=SUBFOLDERS,
        valid_ids=None,
        transform=train_transform,
    )

    # Log class distribution
    logger(
        f"Detected {len(full_dataset.valid_ids)} person classes: {full_dataset.valid_ids}"
    )
    logger(f"Total images found: {len(full_dataset.samples)}")

    # Count images per class
    class_counts = {}
    for _, label in full_dataset.samples:
        class_counts[label] = class_counts.get(label, 0) + 1

    for cid, idx in full_dataset.class_to_idx.items():
        count = class_counts.get(idx, 0)
        logger(f"  Person {cid}: {count} images")

    # Save class mapping
    with open(class_map_path, "w") as f:
        json.dump(full_dataset.class_to_idx, f)
    logger(f"Saved class mapping to {class_map_path}")

    NUM_CLASSES = len(full_dataset.class_to_idx)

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

    logger(f"Dataset split:")
    logger(f"  Training images: {train_size}")
    logger(f"  Validation images: {val_size}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    logger(f"Loading ResNet50 model...")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)
    logger(f"Model loaded and moved to {DEVICE}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    logger(f"\n=== Starting Training ===")
    training_start = time.time()
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        epoch_start = time.time()

        model.train()
        train_loss, correct, total = 0.0, 0, 0

        for batch_idx, (images, labels) in enumerate(train_loader):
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

            # Log every 10 batches
            if (batch_idx + 1) % 10 == 0:
                batch_acc = 100.0 * correct / total
                logger(
                    f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f} | Acc: {batch_acc:.1f}%"
                )

        train_acc = 100.0 * correct / total

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        val_loss = 0.0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = 100.0 * val_correct / val_total
        scheduler.step()

        epoch_duration = time.time() - epoch_start

        logger(f"Epoch {epoch+1}/{EPOCHS} complete ({epoch_duration:.1f}s)")
        logger(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        logger(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        logger(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            logger(f"  ✓ New best model saved! (Val Acc: {val_acc:.2f}%)")

        # ETA calculation
        elapsed = time.time() - training_start
        avg_epoch_time = elapsed / (epoch + 1)
        remaining_epochs = EPOCHS - (epoch + 1)
        eta = avg_epoch_time * remaining_epochs
        logger(f"  ETA: {eta/60:.1f} min remaining")

    total_duration = time.time() - training_start
    logger(f"\n=== Training Complete ===")
    logger(f"Total training time: {total_duration/60:.1f} min")
    logger(f"Best validation accuracy: {best_val_acc:.2f}%")
    logger(f"Model saved to: {model_save_path}")
    logger(f"Class mapping saved to: {class_map_path}")

    return {
        "best_val_acc": best_val_acc,
        "total_duration": total_duration,
        "num_classes": NUM_CLASSES,
        "train_size": train_size,
        "val_size": val_size,
    }
