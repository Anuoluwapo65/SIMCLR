# SIMCLR

This repository contains a PyTorch Lightning implementation of SimCLR on the STL10 dataset, plus a supervised ResNet-18 baseline for comparison.

The workflow is:
1. download or prepare STL10 data
2. pretrain a SimCLR encoder on unlabeled images
3. extract features from the trained encoder
4. train and evaluate a linear classifier on those features
5. train a supervised ResNet baseline

## Project Structure

- `src/augementation.py` - contrastive data augmentation and STL10 dataset loading
- `src/checkpoint.py` - dataset and checkpoint paths, device selection, pretrained file downloader
- `src/train.py` - SimCLR model and pretraining loop
- `src/train2.py` - feature extraction from the trained SimCLR encoder
- `src/eval.py` - logistic regression evaluation and low-shot experiments
- `src/baseline.py` - supervised ResNet-18 baseline

Generated artifacts are saved to:

- `data_path/` - STL10 data
- `checkpoint_path/` - checkpoints and logs
- `train_features.pt` - extracted training features
- `test_features.pt` - extracted test features

## Requirements

Install the core dependencies with pip:

```powershell
pip install torch torchvision pytorch-lightning numpy matplotlib seaborn tqdm
```

The repo also includes a `requirement.txt` file, but the command above matches the packages used by the scripts more closely.

## Setup

1. Clone the repository.
2. Install the dependencies.
3. Run the checkpoint helper to create local folders and download any pretrained files it can find:

```powershell
python -m src.checkpoint
```

## SimCLR Pretraining

Train the contrastive encoder on STL10 unlabeled data:

```powershell
python -m src.train
```

The main hyperparameters are set in `src/train.py` and include:

- `batch_size`
- `hidden_dim`
- `lr`
- `temperature`
- `weight_decay`
- `max_epochs`

## Feature Extraction

After SimCLR training, extract encoder features for the labeled train and test splits:

```powershell
python -m src.train2
```

This script saves:

- `train_features.pt`
- `test_features.pt`

## Linear Evaluation

Run the linear probe and low-shot evaluation on the extracted features:

```powershell
python -m src.eval
```

This script evaluates logistic regression on different labeled subset sizes and prints test accuracy for each setting.

## Supervised Baseline

Train the supervised ResNet-18 baseline directly on STL10:

```powershell
python -m src.baseline
```

## Notes

- The code is organized for research and experimentation, not for a packaged training library.
- If CUDA is available, the scripts use it automatically through `src.checkpoint`.
- Several scripts download STL10 automatically when `download=True` is set in the dataset loader.
- The repository uses fixed local paths for checkpoints and extracted features, so keep the project root consistent when running the scripts.

## License

No license file is included. Add one before distributing or reusing the project publicly.
