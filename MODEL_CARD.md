# Model Card: CIFAR-10 ResNet18 Classifier

## 1. Model overview

This model is a ten-class image classifier built using transfer learning with a pretrained ResNet18 backbone.

It is designed as an educational demonstration of image classification, model training, validation, evaluation, checkpoint restoration and reusable inference.

**Intended use:** Learning and experimentation with image classification.

**Out-of-scope use:** Production decisions, safety-critical applications, medical diagnosis, financial decisions or other consequential decisions.

## 2. Dataset and provenance

**Dataset:** Classroom-provided CIFAR-10 subset.

**Original dataset:** CIFAR-10, created by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton.

**Original dataset reference:**
https://www.cs.toronto.edu/~kriz/cifar.html

**Licence and terms:** The supplied classroom archive does not contain a licence file or source manifest. The exact provenance and licence/terms of this particular subset have not been independently verified. No specific licence is claimed for the classroom archive.

**Dataset size:**

| Split | Total images | Images per class |
|---|---:|---:|
| Training | 900 | 90 |
| Validation | 300 | 30 |
| Held-out test | 300 | 30 |
| Total | 1,500 | 150 |

The training and validation images are selected from a 1,200-image pool. The held-out test set contains a separate 300 images.

**Labels:**

1. airplane
2. automobile
3. bird
4. cat
5. deer
6. dog
7. frog
8. horse
9. ship
10. truck

**Known coverage gaps:**
- The subset is much smaller than the full CIFAR-10 dataset.
- The exact subset-selection procedure is not documented in the supplied archive.
- The dataset does not represent the full diversity of real-world images.
- The dataset's precise licence and redistribution terms are not established by the supplied files.

## 3. Model architecture

| Component | Configuration |
|---|---|
| Architecture | ResNet18 |
| Pretrained weights | Torchvision ResNet18 default pretrained weights |
| Backbone | Frozen |
| Classification head | New fully connected layer with 10 outputs |
| Fine-tuning | No backbone fine-tuning in this baseline |
| Loss function | CrossEntropyLoss |
| Optimizer | AdamW |
| Learning rate | 0.0005 |

The final classification layer is adapted to predict the ten CIFAR-10 classes.

## 4. Training configuration

| Setting | Value |
|---|---|
| Random seed | 42 |
| Device | CPU |
| Training batch size | 16 |
| Evaluation batch size | 32 |
| Epochs | 2 |
| Training examples | 900 |
| Validation examples | 300 |
| Optimizer | AdamW |
| Learning rate | 0.0005 |

**Training loss:**

| Epoch | Training loss | Validation accuracy |
|---|---:|---:|
| 1 | 2.1376 | 45.33% |
| 2 | 1.6757 | 59.33% |

The best validation checkpoint was saved after epoch 2.

## 5. Baseline and evaluation

**Majority-class baseline:** 10.00% accuracy, because the dataset is balanced across ten classes.

**Best validation accuracy:** 59.33%.

**Initial diagnostic held-out test accuracy:** 61.33% (184 correct predictions out of 300).

Additional test metrics:

| Metric | Score |
|---|---:|
| Macro precision | 0.64 |
| Macro recall | 0.61 |
| Macro F1-score | 0.59 |
| Weighted F1-score | 0.59 |

### Class-wise test metrics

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

### Observed error patterns

The most frequent observed confusion pairs were:

| Actual class | Predicted class | Error count |
|---|---|---:|
| Automobile | Truck | 16 |
| Bird | Frog | 10 |
| Cat | Frog | 7 |
| Cat | Dog | 7 |
| Horse | Deer | 6 |
| Deer | Horse | 5 |
| Airplane | Ship | 5 |

Bird and cat have the lowest F1-scores. Automobile also has low recall.

These errors indicate difficulty distinguishing some visually similar categories.

### Evaluation transparency

The held-out test results were inspected during the initial baseline workflow. Consequently, the reported test metrics are diagnostic results and should not be described as a completely untouched final blind-test estimate.

Future model selection and hyperparameter tuning should use validation data only.

The current prediction CSV contains actual labels, predicted labels and correctness flags, but does not include image IDs. Therefore, this card reports verified class-level error patterns rather than claiming specific individual image examples.

## 6. Input preprocessing and inference

**Accepted upload formats:** PNG, JPG and JPEG.

**Input validation:** Images must be decodable and must not exceed the configured 2048 × 2048 pixel limit.

**Colour conversion:** Uploaded images are converted to RGB.

**Training preprocessing:**
- Resize to 256 pixels.
- Random resized crop to 224 × 224.
- Random horizontal flip.
- Convert to tensor.
- ImageNet normalization.

**Evaluation and inference preprocessing:**
- Deterministic preprocessing associated with the pretrained ResNet18 weights.
- Resize/crop to the expected 224 × 224 model input.
- Convert to tensor.
- Apply the same ImageNet normalization.

**Model input tensor:** Three RGB channels, 224 × 224 spatial dimensions, floating-point tensor.

The reusable inference implementation is provided in `inference.py`.

The inference pipeline restores the checkpoint and applies the matching evaluation preprocessing before generating predictions.

## 7. Confidence interpretation

The inference function returns the top three predicted classes and their softmax confidence scores.

These scores represent the model's output probabilities. They are not guarantees of correctness and should not be interpreted as calibrated probabilities.

Images outside the CIFAR-10 categories may still receive one of the ten available class predictions.

## 8. Compute and reproducibility

| Item | Value |
|---|---|
| Python | 3.12.10 |
| PyTorch | 2.16.0+cpu |
| Torchvision | 0.29.2+cpu |
| Device | CPU |
| Random seed | 42 |
| Training epochs | 2 |
| Training batch size | 16 |
| Evaluation batch size | 32 |

The training script sets random seeds and uses balanced class selection and a stratified train/validation split.

**Checkpoint location:** `artifacts/resnet18_cifar10_best.pt`

**Generated evaluation files:**
- `artifacts/learning_curve.png`
- `artifacts/confusion_matrix.png`
- `artifacts/test_predictions.csv`

These generated files are excluded from Git and must be created locally by running the training script.

## 9. Limitations and risks

- The model was trained on a small classroom subset.
- Only two training epochs were completed.
- The ResNet18 backbone remains frozen in this baseline.
- Performance varies substantially between classes.
- Bird and cat classification performance is weak.
- Automobile and truck are frequently confused.
- The model may perform poorly on images with different resolution, lighting, backgrounds or visual distributions.
- Poor image quality and unusual image content may reduce prediction reliability.
- Confidence scores are not guarantees of correctness.
- CPU training is computationally slower than GPU training.
- The exact licence and provenance of the classroom subset remain unverified.
- Uploaded images should not contain private or sensitive personal information.

## 10. Responsible use

This model is intended for educational experimentation only.

Do not use it for medical, financial, safety-critical or other consequential decisions. Do not treat predictions as verified facts or confidence scores as certainty.

Respect the dataset's applicable usage terms and do not distribute the classroom archive as though its licence had been independently established.
