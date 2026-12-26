from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import MobileNet_V3_Large_Weights

# Configuration
SEED = 42
BATCH_SIZE = 32
EPOCHS = 5
IMAGE_SIZE = 224

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print("Training device:", DEVICE)

# Dataset
IMAGE_DIR = Path("data/raw/images")
OUTPUT_DIR = Path("models")
REPORT_DIR = Path("reports")

paths = sorted(
    list(IMAGE_DIR.glob("*.jpg")) +
    list(IMAGE_DIR.glob("*.jpeg"))
)

records = []

for path in paths:
    breed = path.stem.rsplit("_", 1)[0]
    records.append({
        "path": str(path),
        "breed": breed
    })

df = pd.DataFrame(records)

classes = sorted(df["breed"].unique())
class_to_idx = {name: i for i, name in enumerate(classes)}

df["label"] = df["breed"].map(class_to_idx)

print("Images:", len(df))
print("Breeds:", len(classes))

# Stratified train / validation / test split
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=SEED
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=SEED
)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

# Transforms
weights = MobileNet_V3_Large_Weights.DEFAULT

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class PetDataset(Dataset):
    def __init__(self, data, transform):
        self.data = data.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        with Image.open(row["path"]) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, int(row["label"])

train_loader = DataLoader(
    PetDataset(train_df, train_transform),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    PetDataset(val_df, eval_transform),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    PetDataset(test_df, eval_transform),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# MobileNetV3 transfer learning
model = models.mobilenet_v3_large(weights=weights)

for param in model.features.parameters():
    param.requires_grad = False

in_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    in_features,
    len(classes)
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.classifier.parameters(),
    lr=0.001
)

# Training
best_val_accuracy = 0.0
history = []

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # Validation
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_accuracy = correct / total

    epoch_result = {
        "epoch": epoch + 1,
        "train_loss": train_loss / len(train_loader),
        "val_loss": val_loss / len(val_loader),
        "val_accuracy": val_accuracy
    }

    history.append(epoch_result)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {epoch_result['train_loss']:.4f} | "
        f"Val Loss: {epoch_result['val_loss']:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            OUTPUT_DIR / "animalvision_mobilenetv3.pth"
        )

# Final evaluation on untouched test set
model.load_state_dict(
    torch.load(
        OUTPUT_DIR / "animalvision_mobilenetv3.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1).cpu().numpy()

        y_pred.extend(predictions)
        y_true.extend(labels.numpy())

accuracy = accuracy_score(y_true, y_pred)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

print("\n===== FINAL TEST RESULTS =====")
print(f"Test Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
))

# Save artifacts
torch.save(
    model.state_dict(),
    OUTPUT_DIR / "animalvision_mobilenetv3.pth"
)

with open(OUTPUT_DIR / "classes.json", "w") as f:
    json.dump(classes, f, indent=2)

pd.DataFrame(history).to_csv(
    REPORT_DIR / "training_history.csv",
    index=False
)

with open(REPORT_DIR / "classification_report.json", "w") as f:
    json.dump(report, f, indent=2)

np.save(
    REPORT_DIR / "confusion_matrix.npy",
    confusion_matrix(y_true, y_pred)
)

with open(REPORT_DIR / "test_metrics.json", "w") as f:
    json.dump({
        "test_accuracy": accuracy,
        "best_validation_accuracy": best_val_accuracy,
        "test_samples": len(test_df),
        "classes": len(classes),
        "device": str(DEVICE)
    }, f, indent=2)

print("\nMODEL TRAINING COMPLETE!")
print("Model:", OUTPUT_DIR / "animalvision_mobilenetv3.pth")
print("Reports:", REPORT_DIR)
