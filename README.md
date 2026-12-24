# hippocampus

Code for a study of hippocampus segmentation across datasets (HarP, Dryad, CC359, MSD) and a two-stage
generator that makes new hippocampus shapes and matching MRI crops to train more robust segmenters.

This repository holds code only. The scans, labels and the ADNI table are not included and must not be added.

## Run in Colab

Open `notebooks/colab.ipynb` in Google Colab and follow the first cell:
https://colab.research.google.com/github/sina-sabzevar/hippocampus/blob/claude/project-thread-eqj75c/notebooks/colab.ipynb

## Layout

| File | Purpose |
|---|---|
| `hippo/data.py` | Build one cached array file from the four preprocessed dataset folders |
| `hippo/seg.py` | Train a 3D U-Net segmenter on chosen cases, test on all validation and test cases |
| `hippo/atrophy.py` | Simulated shrinkage of real image and label pairs (baseline for the generator) |
| `hippo/deform.py` | Baseline: divergence-driven diffeomorphic volume change in the style of BrainAug |
| `hippo/diffusion.py` | Conditional 3D diffusion model |
| `hippo/train_gen.py` | Train the mask stage or the image stage of the generator |
| `hippo/sample.py` | Generate synthetic image and label pairs |
| `hippo/jobs.py` | Run a named set of experiments; skips finished runs and resumes interrupted ones |
| `hippo/summary.py` | Collect results into one table |

Requirements: Python 3.10+, PyTorch 2.4+, numpy, scipy, nibabel.
