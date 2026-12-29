
"""
PSEB AI Bootcamp - Assignment 4
CIFAR-10 Image Classification using Transfer Learning (ResNet18)

This script:
1. Loads the offline CIFAR-10 classroom dataset.
2. Creates balanced training, validation and held-out test splits.
3. Trains a pretrained ResNet18 model.
4. Saves the best checkpoint using validation accuracy.
5. Evaluates the selected model on the test set once.
6. Saves learning curves, confusion matrix and test predictions.
"""

from pathlib import Path
import argparse
import csv
import random
import zipfile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# --------------------------------------------------
# 1. PROJECT PATHS AND CLASS LABELS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
ARTIFACTS = PROJECT_DIR / "artifacts"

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


# --------------------------------------------------
# 2. CUSTOM DATASET CLASS
# --------------------------------------------------

class ArrayImageDataset(Dataset):
    """Wrap NumPy RGB image arrays so torchvision transforms work."""

    def __init__(
        self,
        images: np.ndarray,
        targets: list[int],
        transform,
    ):
        self.images = images
        self.targets = targets
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])
        image = self.transform(image)

        return image, self.targets[index]


# --------------------------------------------------
# 3. LOAD OFFLINE CIFAR-10 DATASET
# --------------------------------------------------

def load_offline_cifar10():
    """Extract and load the offline classroom CIFAR-10 dataset."""

    zip_path = DATA_DIR / "cifar10_classroom_subset.zip"
    npz_path = DATA_DIR / "cifar10_subset.npz"

    if not zip_path.exists() and not npz_path.exists():
        raise FileNotFoundError(
            f"Dataset ZIP not found: {zip_path}"
        )

    if not npz_path.exists():
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(DATA_DIR)

    if not npz_path.exists():
        raise FileNotFoundError(
            f"Dataset extraction did not produce: {npz_path}"
        )

    bundle = np.load(npz_path, allow_pickle=False)

    return (
        bundle["train_images"],
        bundle["train_labels"].tolist(),
        bundle["test_images"],
        bundle["test_labels"].tolist(),
    )


# --------------------------------------------------
# 4. BALANCED DATA SELECTION
# --------------------------------------------------

def choose_balanced_indices(labels, per_class, seed):
    """Choose an equal number of images from each of the 10 classes."""

    random_generator = random.Random(seed)
    selected = []

    for class_id in range(len(CLASS_NAMES)):

        class_indices = [
            index
            for index, label in enumerate(labels)
            if label == class_id
        ]

        if len(class_indices) < per_class:
            raise ValueError(
                f"Class {CLASS_NAMES[class_id]} has only "
                f"{len(class_indices)} images; "
                f"{per_class} are required."
            )

        selected.extend(
            random_generator.sample(class_indices, per_class)
        )

    random_generator.shuffle(selected)

    return selected


# --------------------------------------------------
# 5. MODEL EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(model, loader, device):
    """Evaluate a model without updating its weights."""

    model.eval()

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            scores = model(images)

            predictions = scores.argmax(dim=1).cpu()

            actual_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.tolist())

    if not actual_labels:
        raise ValueError("Evaluation dataset is empty.")

    correct = sum(
        actual == predicted
        for actual, predicted in zip(
            actual_labels,
            predicted_labels,
        )
    )

    accuracy = correct / len(actual_labels)

    return actual_labels, predicted_labels, accuracy


# --------------------------------------------------
# 6. MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Train a ResNet18 CIFAR-10 image classifier."
    )

    parser.add_argument(
        "--per-class",
        type=int,
        default=30,
        help="Number of held-out test images per class.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of training epochs.",
    )

    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Unfreeze ResNet18 layer4 for fine-tuning.",
    )

    args = parser.parse_args()

    if args.per_class < 1:
        parser.error("--per-class must be at least 1.")

    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")

    # Reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Create artifacts directory
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # Select available computing device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 55)
    print("PSEB ASSIGNMENT 4 - CIFAR-10 TRANSFER LEARNING")
    print("=" * 55)
    print("Device:", device)
    print("Epochs:", args.epochs)
    print("Test images per class:", args.per_class)
    print("Fine-tuning enabled:", args.fine_tune)

    # --------------------------------------------------
    # 7. PREPROCESSING AND AUGMENTATION
    # --------------------------------------------------

    weights = ResNet18_Weights.DEFAULT

    preprocessing = weights.transforms()

    mean = preprocessing.mean
    standard_deviation = preprocessing.std

    training_transform = transforms.Compose([

        transforms.Resize(256),

        transforms.RandomResizedCrop(224),

        transforms.RandomHorizontalFlip(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean,
            standard_deviation,
        ),
    ])

    # Validation and test images use deterministic preprocessing.
    evaluation_transform = weights.transforms()

    # --------------------------------------------------
    # 8. LOAD DATA
    # --------------------------------------------------

    print("\nLoading CIFAR-10 dataset...")

    (
        train_imgs,
        train_lbls,
        test_imgs,
        test_lbls,
    ) = load_offline_cifar10()

    print("Training pool images:", len(train_imgs))
    print("Held-out test images:", len(test_imgs))

    training_dataset = ArrayImageDataset(
        train_imgs,
        train_lbls,
        training_transform,
    )

    evaluation_training_dataset = ArrayImageDataset(
        train_imgs,
        train_lbls,
        evaluation_transform,
    )

    test_dataset = ArrayImageDataset(
        test_imgs,
        test_lbls,
        evaluation_transform,
    )

    # --------------------------------------------------
    # 9. TRAIN / VALIDATION / TEST SPLIT
    # --------------------------------------------------

    all_training_indices = choose_balanced_indices(
        training_dataset.targets,
        args.per_class * 4,
        seed=42,
    )

    train_indices = []
    validation_indices = []

    # Stratified split: 75% training and 25% validation.
    for class_id in range(len(CLASS_NAMES)):

        class_indices = [
            index
            for index in all_training_indices
            if training_dataset.targets[index] == class_id
        ]

        train_indices.extend(
            class_indices[: args.per_class * 3]
        )

        validation_indices.extend(
            class_indices[args.per_class * 3 :]
        )

    # Separate held-out test set.
    test_indices = choose_balanced_indices(
        test_dataset.targets,
        args.per_class,
        seed=99,
    )

    train_subset = Subset(
        training_dataset,
        train_indices,
    )

    validation_subset = Subset(
        evaluation_training_dataset,
        validation_indices,
    )

    test_subset = Subset(
        test_dataset,
        test_indices,
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=16,
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_subset,
        batch_size=32,
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=32,
    )

    print("\nDataset split:")
    print("Training images:", len(train_subset))
    print("Validation images:", len(validation_subset))
    print("Test images:", len(test_subset))

    # --------------------------------------------------
    # 10. BASELINE
    # --------------------------------------------------

    baseline_accuracy = 1.0 / len(CLASS_NAMES)

    print(
        f"\nBalanced majority baseline: "
        f"{baseline_accuracy:.2%}"
    )

    # --------------------------------------------------
    # 11. RESNET18 MODEL
    # --------------------------------------------------

    print("\nLoading pretrained ResNet18...")

    model = resnet18(weights=weights)

    # Freeze pretrained backbone.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Replace original ImageNet classifier with 10 CIFAR-10 classes.
    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES),
    )

    # Optional fine-tuning of the final convolutional block.
    if args.fine_tune:

        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

    model = model.to(device)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    # --------------------------------------------------
    # 12. LOSS FUNCTION AND OPTIMIZER
    # --------------------------------------------------

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=0.0005,
    )

    loss_function = nn.CrossEntropyLoss()

    # --------------------------------------------------
    # 13. TRAINING LOOP
    # --------------------------------------------------

    best_validation_accuracy = -1.0

    best_checkpoint = (
        ARTIFACTS / "resnet18_cifar10_best.pt"
    )

    training_losses = []
    validation_accuracies = []

    print("\nStarting model training...\n")

    for epoch in range(args.epochs):

        model.train()

        # When the backbone is frozen, keep its BatchNorm layers
        # in evaluation mode and train only the classifier head.
        if not args.fine_tune:

            model.eval()
            model.fc.train()

        total_loss = 0.0
        total_rows = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            scores = model(images)

            loss = loss_function(
                scores,
                labels,
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            total_rows += labels.size(0)

        # Validation evaluation after each epoch.
        _, _, validation_accuracy = evaluate(
            model,
            validation_loader,
            device,
        )

        average_loss = total_loss / total_rows

        training_losses.append(average_loss)

        validation_accuracies.append(
            validation_accuracy
        )

        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"train_loss={average_loss:.4f}, "
            f"validation_accuracy={validation_accuracy:.2%}"
        )

        # Save the first checkpoint even if accuracy is zero.
        # Later checkpoints replace it only when validation improves.
        if (
            epoch == 0
            or validation_accuracy > best_validation_accuracy
        ):

            best_validation_accuracy = validation_accuracy

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "fine_tune": args.fine_tune,
                    "per_class_training_examples": (
                        args.per_class * 3
                    ),
                    "weights_name": "ResNet18_Weights.DEFAULT",
                    "mean": mean,
                    "std": standard_deviation,
                },
                best_checkpoint,
            )

            print("Best validation checkpoint saved.")

    # --------------------------------------------------
    # 14. LEARNING CURVE
    # --------------------------------------------------

    print("\nCreating learning curve...")

    figure, loss_axis = plt.subplots(
        figsize=(8, 5)
    )

    loss_axis.plot(
        range(1, len(training_losses) + 1),
        training_losses,
        marker="o",
        label="Training loss",
    )

    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Training loss")

    accuracy_axis = loss_axis.twinx()

    accuracy_axis.plot(
        range(1, len(validation_accuracies) + 1),
        validation_accuracies,
        marker="s",
        label="Validation accuracy",
    )

    accuracy_axis.set_ylabel("Validation accuracy")

    figure.suptitle(
        "ResNet18 Training and Validation Performance"
    )

    figure.tight_layout()

    figure.savefig(
        ARTIFACTS / "learning_curve.png",
        dpi=150,
    )

    plt.close(figure)

    # --------------------------------------------------
    # 15. ONE-TIME HELD-OUT TEST EVALUATION
    # --------------------------------------------------

    print("\nLoading best validation checkpoint...")

    checkpoint = torch.load(
        best_checkpoint,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    print("Evaluating on held-out test set...")

    actual, predicted, test_accuracy = evaluate(
        model,
        test_loader,
        device,
    )

    print(
        f"\nFinal held-out test accuracy: "
        f"{test_accuracy:.2%}"
    )

    print("\nClass-wise evaluation:")

    print(
        classification_report(
            actual,
            predicted,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    # --------------------------------------------------
    # 16. CONFUSION MATRIX
    # --------------------------------------------------

    print("Creating confusion matrix...")

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(CLASS_NAMES))),
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_NAMES,
    )

    display.plot(
        xticks_rotation=45,
        cmap="Blues",
        colorbar=False,
    )

    plt.title("CIFAR-10 Test Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        ARTIFACTS / "confusion_matrix.png",
        dpi=150,
    )

    plt.close()

    # --------------------------------------------------
    # 17. SAVE INDIVIDUAL TEST PREDICTIONS
    # --------------------------------------------------

    predictions_path = (
        ARTIFACTS / "test_predictions.csv"
    )

    with predictions_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "actual_label",
            "predicted_label",
            "correct",
        ])

        for actual_label, predicted_label in zip(
            actual,
            predicted,
        ):

            writer.writerow([
                CLASS_NAMES[actual_label],
                CLASS_NAMES[predicted_label],
                actual_label == predicted_label,
            ])

    # --------------------------------------------------
    # 18. FINAL OUTPUT SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("TRAINING AND EVALUATION COMPLETED")
    print("=" * 55)

    print("Device:", device)
    print("Best validation accuracy:", f"{best_validation_accuracy:.2%}")
    print("Held-out test accuracy:", f"{test_accuracy:.2%}")

    print("\nGenerated files:")

    print("Checkpoint:", best_checkpoint)

    print(
        "Learning curve:",
        ARTIFACTS / "learning_curve.png",
    )

    print(
        "Confusion matrix:",
        ARTIFACTS / "confusion_matrix.png",
    )

    print(
        "Test predictions:",
        predictions_path,
    )


# --------------------------------------------------
# 19. PYTHON ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
