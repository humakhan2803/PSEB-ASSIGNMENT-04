# CIFAR-10 Image Classification with ResNet18

## Project overview

This project implements a reproducible image-classification workflow using PyTorch transfer learning and a Streamlit prediction interface.

A pretrained ResNet18 model is adapted to classify images into the 10 CIFAR-10 categories. The project covers dataset preparation, train/validation/test splitting, baseline comparison, model training, evaluation, checkpoint saving, reusable inference, and an interactive application.

This is an educational demonstration, not a production image-recognition system.

## Task and labels

**Task:** Multi-class image classification.

**Input:** An RGB image.

**Output:** One of ten predicted CIFAR-10 classes, with confidence scores.

The ten classes are:

- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

## Dataset and provenance

The project uses a classroom-provided, balanced CIFAR-10 subset.

| Split | Images | Images per class |
|---|---:|---:|
| Training | 900 | 90 |
| Validation | 300 | 30 |
| Held-out test | 300 | 30 |
| **Total** | **1,500** | **150** |

The classroom archive contains `cifar10_subset.npz`, with 1,200 training/validation-pool images and 300 separate held-out test images.

**Provenance limitation:** The supplied archive does not include a separate source manifest, licence file, or documentation of the exact subset-selection process. The original CIFAR-10 source is identified, but the precise provenance and licence/terms of this classroom subset have not been independently verified. No specific licence is claimed for the classroom archive.

Original CIFAR-10 dataset information:
https://www.cs.toronto.edu/~kriz/cifar.html

## Data splitting and baseline

A balanced selection is made from the 1,200-image training pool.

- 75% training: 900 images.
- 25% validation: 300 images.
- Separate held-out test set: 300 images.
- Random seed: `42`.
- Stratified splitting preserves class balance.

The majority-class baseline for this balanced ten-class task is **10% accuracy**.

## Model and training configuration

| Setting | Value |
|---|---|
| Architecture | ResNet18 |
| Initial weights | Torchvision pretrained ResNet18 weights |
| Transfer learning | Frozen backbone, trainable final classification layer |
| Output classes | 10 |
| Loss | CrossEntropyLoss |
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| Training batch size | 16 |
| Evaluation batch size | 32 |
| Epochs | 2 |
| Random seed | 42 |
| Device | CPU |

The final fully connected layer is replaced with a ten-output classification layer. The pretrained backbone is frozen for the baseline experiment.

### Image preprocessing and augmentation

Training images use:

- Resize to 256 pixels.
- Random resized crop to 224 x 224.
- Random horizontal flip.
- Conversion to tensor.
- ImageNet normalization associated with the pretrained ResNet18 weights.

Validation and test images use deterministic preprocessing associated with the same pretrained weights.

Inference uses matching evaluation preprocessing.

## Training and evaluation results

### Baseline and validation

| Metric | Result |
|---|---:|
| Majority-class validation baseline | 10.00% |
| Epoch 1 validation accuracy | 45.33% |
| Epoch 2 validation accuracy | 59.33% |
| Best validation checkpoint | Epoch 2 |

### Held-out test results

The initial diagnostic evaluation produced:

| Metric | Result |
|---|---:|
| Test accuracy | 61.33% |
| Correct predictions | 184 / 300 |
| Macro precision | 0.64 |
| Macro recall | 0.61 |
| Macro F1-score | 0.59 |
| Weighted F1-score | 0.59 |

**Evaluation transparency:** The test result was inspected during the initial baseline workflow. It must therefore be treated as an initial diagnostic result, not as a completely untouched final blind-test estimate. Future model and hyperparameter choices should be based on validation data only.

### Class-wise test performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Airplane | 0.76 | 0.63 | 0.69 |
| Automobile | 0.92 | 0.40 | 0.56 |
| Bird | 0.41 | 0.23 | 0.30 |
| Cat | 0.70 | 0.23 | 0.35 |
| Deer | 0.53 | 0.60 | 0.56 |
| Dog | 0.67 | 0.73 | 0.70 |
| Frog | 0.53 | 0.90 | 0.67 |
| Horse | 0.65 | 0.57 | 0.61 |
| Ship | 0.75 | 0.90 | 0.82 |
| Truck | 0.51 | 0.93 | 0.66 |

### Error analysis

The most frequent observed misclassifications were:

| Actual class | Predicted class | Errors |
|---|---|---:|
| Automobile | Truck | 16 |
| Bird | Frog | 10 |
| Cat | Frog | 7 |
| Cat | Dog | 7 |
| Horse | Deer | 6 |
| Deer | Horse | 5 |
| Airplane | Ship | 5 |

Bird and cat were the weakest classes by F1-score. Automobile recall was also low. These results show that the model struggles with some visually similar categories.

The results are based on a small balanced test subset, so class-wise metrics may vary substantially with a different sample.

## Project structure

```text
PSEB-ASSIGNMENT-04/
|-- data/
|   `-- README.md
|-- sample_images/
|-- tests/
|   `-- test_inference_contracts.py
|-- artifacts/                  # Generated locally; not committed
|-- app.py
|-- train.py
|-- inference.py
|-- vision.py
|-- requirements.txt
|-- MODEL_CARD.md
|-- PROJECT-BRIEF.md
`-- README.md
```

Dataset archives, extracted arrays, model checkpoints, and generated evaluation artifacts are kept locally and excluded from Git.

## Setup

Use Python 3.12 or a compatible Python version supported by the installed PyTorch and torchvision packages.

From the project root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the virtual environment is already active, skip the activation step.

## Train the model

Run from the repository root:

```powershell
python train.py --per-class 30 --epochs 2
```

The script prepares the balanced train/validation split, trains the model, saves the best validation checkpoint, and generates evaluation artifacts.

The first run may download pretrained ResNet18 weights if they are not already cached.

Generated files are saved in `artifacts/`:

- `resnet18_cifar10_best.pt`
- `learning_curve.png`
- `confusion_matrix.png`
- `test_predictions.csv`

The current training script also runs held-out test evaluation. Avoid using test results to select future experiments.

## Run the Streamlit application

After generating the checkpoint:

```powershell
streamlit run app.py
```

The application accepts PNG and JPEG uploads, validates the image, and displays the predicted class and top three prediction scores.

An unrelated real-world image may still receive one of the ten CIFAR-10 class predictions. Confidence scores are model probabilities, not guarantees of correctness.

## Run tests

From the repository root:

```powershell
python -m pytest -q
```

## Reusable inference

`inference.py` provides these reusable functions:

- `validate_image_upload(image)` checks whether an image is valid and within the allowed dimensions.
- `load_vision_model()` restores the saved checkpoint and matching preprocessing.
- `predict_image(image, model, transform, class_names)` returns the top predictions and confidence scores.

The inference pipeline converts uploaded images to RGB and applies evaluation preprocessing associated with the pretrained weights.

## Limitations and responsible use

- The dataset is a small classroom subset, not the complete CIFAR-10 dataset.
- The model is trained for only two epochs on CPU.
- The ResNet18 backbone is frozen in the baseline experiment.
- Bird and cat classification performance is weak.
- Some visually similar categories are confused.
- The classroom subset's exact provenance and licence have not been independently verified.
- Predictions on unrelated real-world images are not reliable.
- Confidence scores should not be interpreted as certainty.
- This project is for learning and demonstration, not safety-critical or production decisions.

## Reproducibility and compute

The training script sets random seeds and uses a fixed balanced selection and stratified split. CPU execution is supported. A GPU is optional.

Training settings can be adjusted using the script's command-line arguments, but changes should be recorded and evaluated using validation data.

Do not commit:

- `.venv/`
- Downloaded datasets or extracted dataset arrays.
- Model checkpoints.
- Generated artifacts.
- Python cache files.

These files are excluded through `.gitignore`.

## Dataset reference

Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Technical report, University of Toronto.

Original dataset: https://www.cs.toronto.edu/~kriz/cifar.html