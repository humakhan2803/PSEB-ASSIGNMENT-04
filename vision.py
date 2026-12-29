
"""
Reusable image inference module for the CIFAR-10 ResNet18 classifier.
"""

from pathlib import Path

import torch
from torch import nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_DIR / "artifacts" / "resnet18_cifar10_best.pt"

# CIFAR-10 class labels
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

# Automatically select GPU when available; otherwise use CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validate_image_upload(image: Image.Image) -> bool:
    """Check whether an uploaded PIL image has valid dimensions."""
    return (
        isinstance(image, Image.Image)
        and image.width > 0
        and image.height > 0
        and image.width <= 2048
        and image.height <= 2048
    )


def load_vision_model():
    """
    Load the trained ResNet18 checkpoint and matching preprocessing.

    Returns:
        model, image_transform, class_names
    """
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}. "
            "Please train the model first using train.py."
        )

    # Recreate the same ten-class ResNet18 architecture.
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    # Load the trained model parameters.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(checkpoint["state_dict"])

    class_names = checkpoint.get("class_names", CLASS_NAMES)

    if len(class_names) != len(CLASS_NAMES):
        raise ValueError("Checkpoint contains an unexpected number of classes.")

    model = model.to(DEVICE)
    model.eval()

    # Use the preprocessing expected by pretrained ResNet18.
    image_transform = ResNet18_Weights.DEFAULT.transforms()

    return model, image_transform, class_names


def predict_image(image, model, image_transform, class_names):
    """
    Predict the three most likely CIFAR-10 classes for an image.

    Returns:
        List of dictionaries containing class_name and confidence.
    """
    if not validate_image_upload(image):
        raise ValueError(
            "Upload a valid image no larger than 2048 x 2048 pixels."
        )

    # ResNet18 expects three color channels.
    image = image.convert("RGB")

    # Apply the same preprocessing used during evaluation.
    image_tensor = image_transform(image).unsqueeze(0).to(DEVICE)

    # Inference does not require gradient calculations.
    with torch.inference_mode():
        scores = model(image_tensor)
        probabilities = torch.softmax(scores, dim=1)

        top_k = min(3, len(class_names))
        top_probabilities, top_indices = probabilities.topk(
            k=top_k,
            dim=1,
        )

    results = []

    for probability, class_index in zip(
        top_probabilities[0].cpu().tolist(),
        top_indices[0].cpu().tolist(),
    ):
        results.append(
            {
                "class_name": class_names[class_index],
                "confidence": probability,
            }
        )

    return results
