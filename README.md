# Demographic-Aware ASD Classification Framework

Official implementation accompanying the manuscript:

**Metaheuristic Hyperparameter Optimization of Deep Neural Networks for Demographic-Aware Autism Spectrum Disorder Classification**

## Overview
This repository contains the reproducible implementation of a demographic-aware deep learning framework for multi-class ASD classification using structural MRI (sMRI) data from the ABIDE cohort.

## Implemented Components
- Structural MRI preprocessing
- Canny Edge Detection (CED)-based ROI localization
- Demographic-aware CNN architectures
- Gender-based ASD classification
- Age-based ASD classification
- Joint age–gender ASD classification
- OptABC hyperparameter optimization
- Five-fold subject/site-disjoint cross-validation
- Statistical significance analysis

## Repository Structure
```text
configs/            Experiment configuration files
datasets/           Dataset loading utilities
preprocessing/      MRI preprocessing scripts
models/             CNN architectures
optimization/       OptABC implementation
training/           Training utilities
evaluation/         Statistical analysis and metrics
splits/             Cross-validation fold definitions
logs/               Training logs
checkpoints/        Model checkpoints
```

## Installation
```bash
pip install -r requirements.txt
```

## Training
```bash
python train.py --task gender
python train.py --task age
python train.py --task joint
```

## Evaluation
```bash
python evaluate.py
```

## Reproducibility
- Fixed random seeds
- Deterministic CUDA configuration
- Subject-disjoint cross-validation
- Site-aware evaluation protocol
- Fold-wise statistical analysis
- Hyperparameter optimization included

## Dataset
ABIDE I and ABIDE II datasets.

## Citation
Please cite the associated publication if this repository is used.