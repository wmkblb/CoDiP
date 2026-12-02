# CoDiP

**Correlation-Aware Visual Distribution Modeling for Generalizable Vision-Language Prompt Learning**

This repository provides the implementation of CoDiP, a framework for generalizable vision-language prompt learning based on correlation-aware visual distribution modeling.

The implementation uses the ViT-B/16 backbone and incorporates hybrid statistical perturbation during training to improve generalization.

## Requirements

Use Python 3.10 and install compatible PyTorch and torchvision builds for your CUDA installation. The environment used for validation has PyTorch 1.12.1 and torchvision 0.13.1 with CUDA 11.3. Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Pretrained CLIP weights and image datasets are not included. CLIP weights are downloaded on first use; set `CODIP_CLIP_CACHE` to change their cache location. See [dataset layout](docs/DATASETS.md) for data preparation. Optional bundled split metadata can be copied without overwriting existing files:

```bash
python scripts/prepare_metadata.py --data-root /path/to/data
```

## Run experiments

All commands accept `--gpu`, `--seeds`, `--output-root`, and `--dry-run`. Set `PYTHON=/path/to/python` to select the interpreter for the shell scripts. Use an existing data root. Outputs and model checkpoints are written under the selected output root.

```bash
# Task 1: train on base classes and evaluate base/new classes
bash scripts/task1/run.sh --data-root /path/to/data --gpu 0 \
  --datasets dtd --seeds 1 2 3 --output-root outputs/task1

# Separate training and evaluation: use the same output root
bash scripts/task1/train.sh --data-root /path/to/data --datasets dtd --output-root outputs/task1
bash scripts/task1/evaluate.sh --data-root /path/to/data --datasets dtd --output-root outputs/task1

# Task 2: train on ImageNet and evaluate cross-dataset transfer
bash scripts/task2/train.sh --data-root /path/to/data --output-root outputs/transfer
bash scripts/task2/evaluate.sh --data-root /path/to/data --output-root outputs/transfer

# Task 3: evaluate ImageNet variants using the Task 2 checkpoints
bash scripts/task3/evaluate.sh --data-root /path/to/data --output-root outputs/transfer

# Task 4: few-shot learning
bash scripts/task4/run.sh --data-root /path/to/data --datasets ucf101 \
  --shots 16 --output-root outputs/task4
```

Use `python scripts/run.py --help` for all options, including individual evaluation, checkpoint location, and custom configuration. Dataset choices correspond to the files in `configs/datasets/`. The launcher records results and the effective perturbation configuration under each output root.

## Configuration

`configs/tasks/task1.yaml`, `task2.yaml`, and `task4.yaml` select hybrid noise with `DSU_RHO: 0.8`; Task 3 evaluates the Task 2 model. The configuration retains the task-specific prompt and optimization settings. To run an alternative configuration, pass its path with `--config`.

For implementation checks, run `python -m pytest -q tests`. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and redistribution status.
