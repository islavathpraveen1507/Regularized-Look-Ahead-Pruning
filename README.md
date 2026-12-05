# Regularized LookAhead Pruning of Deep Neural Networks (L1-LAP)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/Status-Manuscript%20in%20Preparation-blue)](#citation)

Official PyTorch implementation of **Regularized LookAhead Pruning of Deep Neural Networks** (*Manuscript in preparation for IEEE Signal Processing Letters*, 2026).

<p align="center">
  <img width="1766" height="426" alt="Comparison of Magnitude Pruning (MP) vs. LookAhead Pruning (LAP)" src="https://github.com/user-attachments/assets/6c8ee83b-b619-4856-88d3-8f0151438379" />
</p>

---

## Overview

Modern deep neural networks are heavily over-parameterized, creating memory and compute bottlenecks for deployment on resource-constrained edge devices. While Magnitude-Based Pruning (**MP**) evaluates weights locally and LookAhead Pruning (**LAP**) minimizes multi-layer Frobenius distortion across adjacent layers ($W_{i-1}, W_i, W_{i+1}$), both still suffer sharp accuracy collapse at extreme sparsity levels when an optimal sparsity prior is unknown.

This repository introduces **$L_1$-Regularized LookAhead Pruning (`L1-LAP`)**. Motivated by a formal lemma proving that a binary pruning mask $R$ can become sparse *if and only if* the underlying weight tensor $W$ is sparse, `L1-LAP` incorporates an $L_1$ sparsity penalty during pre-pruning training before applying data-free, one-shot LookAhead Pruning. This induces sparser cross-layer distortion scores and lower weight-magnitude variance, preventing catastrophic accuracy collapse even beyond **100×–800× compression**.

---

## Key Results (5-Trial Mean ± Std)

All experiments are averaged over **5 independent random seeds** (`718–722`).

### 1. Zero-Retraining (Data-Free, One-Shot Pruning)
| Architecture (Dataset) | Rem. Weights | Compression | MP | LAP | LAP-FWD | **L1-LAP (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** (CIFAR-10) | 12.11% | **8.26×** | 10.27 ± 0.43 | 10.58 ± 0.99 | 10.57 ± 0.99 | **83.28 ± 2.36** |
| **ResNet-18** (CIFAR-10) | 7.44% | **13.43×** | 10.00 ± 0.00 | 10.25 ± 0.54 | 9.94 ± 0.16 | **77.20 ± 5.55** |
| **VGG-19** (CIFAR-10) | 19.69% | **5.08×** | 10.53 ± 1.19 | 10.00 ± 0.00 | 10.00 ± 0.00 | **79.90 ± 2.44** |
| **Conv-6** (CIFAR-10) | 15.29% | **6.54×** | 12.49 ± 1.49 | 12.46 ± 1.34 | 12.66 ± 1.30 | **62.43 ± 7.77** |
| **MLP** (MNIST) | 0.43% | **231.11×** | 9.77 ± 0.07 | 10.35 ± 1.34 | 12.83 ± 2.43 | **96.33 ± 1.11** |

### 2. Extreme Compression with Retraining
| Architecture (Dataset) | Rem. Weights | Compression | MP | LAP | LAP-FWD | **L1-LAP (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** (CIFAR-10) | 0.78% | **128.16×** | 66.35 ± 0.39 | 67.54 ± 1.35 | 70.13 ± 1.32 | **85.01 ± 0.40** |
| **VGG-19** (CIFAR-10) | 1.24% | **80.41×** | 14.41 ± 2.99 | 39.54 ± 8.59 | 55.73 ± 0.67 | **74.95 ± 4.03** |
| **Conv-6** (CIFAR-10) | 1.06% | **93.91×** | 38.19 ± 1.91 | 39.09 ± 2.69 | 41.20 ± 2.06 | **68.28 ± 2.44** |
| **MLP** (MNIST) | 0.12% | **821.02×** | 32.88 ± 2.73 | 80.58 ± 3.59 | 87.93 ± 0.94 | **95.99 ± 0.26** |

---

## Supported Architectures, Datasets & Methods

* **Architectures:** `ResNet-18`, `ResNet-50`, `VGG-19`, `Conv-6`, `MLP`
* **Datasets:** `CIFAR-10`, `ImageNet-100`, `MNIST`
* **Pruning Methods:** Magnitude Pruning (`MP`), LookAhead Pruning (`LAP`), Forward LookAhead (`LAP_FWD`), and $L_1$-Regularized LookAhead (`L1-LAP`)

---

## Repository Structure

```text
Regularized-Look-Ahead-Pruning/
├── dataset/              # Dataset loaders and preprocessing utilities
├── figs/                 # Figures and sparsity-curve visualizations
├── methods/              # Pruning algorithms (MP, LAP, LAP_FWD, L1-LAP)
├── network/              # Model architectures (ResNet, VGG, Conv-6, MLP)
├── main.py               # Entry point for training, pruning, and evaluation
├── train.py              # Core training and L1-regularized pre-training loops
├── hyperparameter.py     # Hyperparameter configurations per architecture/dataset
├── run_suite.sh          # Automated 5-seed, multi-regime benchmarking suite
├── utils.py              # Masking, logging, and metric utilities
└── README.md
```

---

## Installation & Environment

Tested on Linux GPU clusters (**NVIDIA H100**, CUDA 12.x) with Python 3.10+ and PyTorch.

```bash
git clone [https://github.com/islavathpraveen1507/Regularized-Look-Ahead-Pruning.git](https://github.com/islavathpraveen1507/Regularized-Look-Ahead-Pruning.git)
cd Regularized-Look-Ahead-Pruning

# Install core dependencies
pip install torch torchvision numpy backpack-for-pytorch
```

*(Optional — recommended for large-scale ImageNet-100 runs to prevent VRAM fragmentation):*
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

---

## Reproducing 5-Trial Benchmarks

Use `run_suite.sh` to replicate all 5-seed statistical benchmarks (**Mean ± Std** across seeds `718–722`) without manual intervention.

### 1. Make Script Executable & Select GPU
```bash
chmod +x run_suite.sh
export CUDA_VISIBLE_DEVICES=0
```

### 2. Run Full Benchmark Suites

**MNIST:**
```bash
nohup ./run_suite.sh --dataset mnist --all > mnist_5trials.log 2>&1 &
```

**CIFAR-10:**
```bash
nohup ./run_suite.sh --dataset cifar10 --all > cifar10_5trials.log 2>&1 &
```

**ImageNet-100:**
```bash
nohup ./run_suite.sh --dataset imagenet100 --all > imagenet100_5trials.log 2>&1 &
```

### Experimental Regimes
For each architecture and dataset, `run_suite.sh` automatically evaluates four distinct regimes across 5 random seeds:
1. **No Regularization, No Retraining**
2. **No Regularization, With Retraining**
3. **$L_1$ Regularization, No Retraining**
4. **$L_1$ Regularization, With Retraining**

---

## Citation

If you find this code or our methodology useful in your research, please cite:

```bibtex
@article{praveen2026l1lap,
  title   = {Regularized LookAhead Pruning of Deep Neural Networks},
  author  = {Islavath Praveen and Tarun Dasti and Soumyo Bhattacharjee and Bhattacharya, Saumik and Sen, Debashis},
  journal = {Manuscript in preparation for IEEE Signal Processing Letters},
  year    = {2026}
}
```
````[cite: 2, 5, 6, 10, 11, 12, 13]
