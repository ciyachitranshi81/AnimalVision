import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

MODEL_PATH = Path("models/animalvision_mobilenetv3.pth")
CLASS_PATH = Path("models/classes.json")

with open(CLASS_PATH) as f:
    classes = json.load(f)

model = models.mobilenet_v3_large(weights=None)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    len(classes)
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
)

model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

image_path = Path(
    sys.argv[1] if len(sys.argv) > 1
    else "data/raw/images/British_Shorthair_10.jpg"
)

with Image.open(image_path) as img:
    image = transform(img.convert("RGB")).unsqueeze(0)

image = image.to(DEVICE)

with torch.no_grad():
    probabilities = torch.softmax(model(image), dim=1)[0]

top_probs, top_indices = torch.topk(probabilities, 5)

print("\n===== ANIMALVISION AI PREDICTION =====")
print("Image:", image_path.name)

for rank, (prob, idx) in enumerate(
    zip(top_probs.tolist(), top_indices.tolist()), 1
):
    print(f"{rank}. {classes[idx]}: {prob:.2%}")

print("\nPREDICTION COMPLETE")
