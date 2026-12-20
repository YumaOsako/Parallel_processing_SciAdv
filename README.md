# Predictive Alignment and BPTT RNN Models

Code for training and evaluating the Predictive Alignment RNN and Full-Rank BPTT RNN models on the dual-periodic compositionality task (Osako, Arango, and Asabuki, *Science Advances*, 2027).

## Contents

- `BPTT.py` — Full-rank continuous-time RNN (`FullRankRNN`) and BPTT training utilities (`train`, `loss_mse`, `accuracy_general`).
- `train_models.ipynb` — Streamlined notebook for training and comparing Predictive Alignment (orthogonal / shared feedback) and BPTT RNNs.
- `parallel.ipynb` — Full experiment notebook including the feedback-angle sweep and analysis.
- `pyproject.toml` — Python package metadata and dependencies for `pip install -e .`.
- `environment.yml` — Conda environment definition.

## Environment Setup (Conda)

### Option 1: Create environment and install with `pip install -e .`

```bash
conda create -n predictive-alignment python=3.11 -y
conda activate predictive-alignment
pip install -e .
```

### Option 2: Single-command creation from `environment.yml`

```bash
conda env create -f environment.yml
conda activate predictive-alignment
```

### GPU Support (Optional, CUDA on Windows/Linux)

If you want GPU-accelerated PyTorch for BPTT training, install the CUDA-enabled PyTorch wheel matching your driver before or alongside `pip install -e .`, e.g.:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

### Register Jupyter Kernel (Optional)

```bash
python -m ipykernel install --user --name predictive-alignment --display-name "Python (predictive-alignment)"
```
