# Dataset Documentation

## Dataset overview

This project uses a small, balanced CIFAR-10 classroom subset for image classification.

The dataset contains:

- 1,200 images in the training/validation pool.
- 300 separate held-out test images.
- 10 CIFAR-10 classes.
- 120 images per class in the training/validation pool.
- 30 images per class in the held-out test set.

The training script selects 90 images per class for training and 30 images per class for validation when run with `--per-class 30`.

## Dataset format

The classroom archive is named `cifar10_classroom_subset.zip`. It contains the NumPy dataset file used by the training script.

The training script reads the dataset locally. Internet access is not required for dataset loading after the archive has been provided.

Generated `.npz` and `.zip` dataset files are excluded from Git.

## Original dataset reference

The original CIFAR-10 dataset was created by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton.

Official dataset information:

https://www.cs.toronto.edu/~kriz/cifar.html

**Provenance limitation:** The exact source and preparation history of the classroom subset archive have not been independently verified. Its relationship to the original CIFAR-10 distribution is documented as the project dataset description, not as independently verified archive provenance.

## Licence

The licence or redistribution terms for the supplied classroom subset archive have not been verified. Do not assume that the archive is independently licensed under a particular licence.

## Reproducibility

From the project root, activate the virtual environment and run:

```powershell
python train.py --per-class 30 --epochs 2
```

This creates the training, validation, and evaluation artifacts under the `artifacts/` directory.

See the main project `README.md` for full setup and execution instructions.