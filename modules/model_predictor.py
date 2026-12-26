
import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn

from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "animalvision_mobilenetv3.pth"
CLASS_PATH = ROOT / "models" / "classes.json"


DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists() or not CLASS_PATH.exists():
        raise FileNotFoundError("Model files are missing.")

    with open(CLASS_PATH, encoding="utf-8") as file:
        classes = json.load(file)

    model = models.mobilenet_v3_large(weights=None)

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        len(classes)
    )

    state = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    return model, classes


def predict_breed(image, top_k=5):

    model, classes = load_model()

    image = image.convert("RGB")

    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        probabilities = torch.softmax(
            model(tensor),
            dim=1
        )[0]

    count = min(top_k, len(classes))

    scores, indices = torch.topk(
        probabilities,
        count
    )

    predictions = []

    for score, index in zip(
        scores.cpu().tolist(),
        indices.cpu().tolist()
    ):

        predictions.append({
            "breed": classes[index],
            "confidence": float(score)
        })

    return predictions
