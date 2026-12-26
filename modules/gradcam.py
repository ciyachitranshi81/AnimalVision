
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib

from modules.model_predictor import load_model, TRANSFORM, DEVICE


def generate_gradcam(image):

    model, classes = load_model()

    original = image.convert("RGB")
    tensor = TRANSFORM(original).unsqueeze(0).to(DEVICE)

    activations = {}

    def save_activation(module, inputs, output):
        activations["features"] = output
        output.retain_grad()

    target_layer = model.features[-1]
    hook = target_layer.register_forward_hook(save_activation)

    try:
        model.zero_grad(set_to_none=True)

        logits = model(tensor)
        predicted_index = int(logits.argmax(dim=1).item())

        score = logits[0, predicted_index]
        score.backward()

        feature_map = activations["features"]
        gradients = feature_map.grad

        weights = gradients.mean(dim=(2, 3), keepdim=True)

        cam = (weights * feature_map).sum(dim=1)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(original.height, original.width),
            mode="bilinear",
            align_corners=False
        ).squeeze()

        cam = cam.detach().cpu().numpy()

        cam -= cam.min()
        cam /= cam.max() + 1e-8

        heatmap = matplotlib.colormaps["jet"](cam)[:, :, :3]
        heatmap = Image.fromarray(
            (heatmap * 255).astype(np.uint8)
        )

        overlay = Image.blend(original, heatmap, alpha=0.4)

        return {
            "breed": classes[predicted_index],
            "heatmap": heatmap,
            "overlay": overlay
        }

    finally:
        hook.remove()
