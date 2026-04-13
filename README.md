# Stress Level Classification Using EEG Signals

This repository contains an EEG-based stress classification project, including signal preprocessing, feature extraction, and model training experiments.

## What Is In This Folder

- `Stress level classification.zip`: Main source code and notebooks.
- `DL_Project.pdf`: Full project report.
- `README.md`: Documentation.

After extracting the zip file, the project source looks like this:

```text
Stress level classification/
|-- dataset.py
|-- features.py
|-- filtering_ICA.ipynb
|-- training.ipynb
|-- transformer_gan.py
`-- variables.py
```

## Project Workflow

1. Load EEG recordings and labels (`dataset.py`)
2. Apply ICA-based signal cleaning (`filtering_ICA.ipynb`)
3. Build EEG feature vectors (`features.py`)
4. Train and evaluate models (`training.ipynb`, `transformer_gan.py`)

## Data Layout Expected By Code

The code in `variables.py` expects a `Data` directory inside the extracted project with this structure:

```text
Stress level classification/
|-- Data/
|   |-- raw_data/
|   |-- filtered_data/
|   |-- ica_filtered_data/
|   `-- scales.xls
|-- dataset.py
|-- features.py
|-- filtering_ICA.ipynb
|-- training.ipynb
|-- transformer_gan.py
`-- variables.py
```

Important details from implementation:

- Labels are read from `Data/scales.xls`.
- Supported test types are `Arithmetic`, `Mirror`, and `Stroop`.
- `ica_filtered` data is currently used with `Arithmetic` in the loader logic.
- Sampling frequency is set to 128 Hz (`SFREQ = 128`).

## Dependencies

Based on the actual imports in scripts and notebooks:

- numpy
- pandas
- scipy
- tensorflow
- scikit-learn
- mne
- mne-features
- matplotlib
- openpyxl
- jupyter

Python 3.9 or newer is recommended.

## Setup (Windows PowerShell)

1. Extract project files:

```powershell
Expand-Archive -Path ".\Stress level classification.zip" -DestinationPath "." -Force
```

2. Move into extracted directory:

```powershell
Set-Location ".\Stress level classification"
```

3. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install required packages:

```powershell
pip install numpy pandas scipy tensorflow scikit-learn mne mne-features matplotlib openpyxl jupyter
```

## Run

1. Start Jupyter:

```powershell
jupyter notebook
```

2. Open and run notebooks in this order:

- `filtering_ICA.ipynb`
- `training.ipynb`

## File Guide

- `dataset.py`: Loads `.mat` EEG files, loads Excel labels, formats labels, and creates 1-second epochs.
- `features.py`: Computes time-domain, spectral, entropy, and fractal EEG features.
- `filtering_ICA.ipynb`: ICA preprocessing workflow for signal cleaning.
- `training.ipynb`: Main experimentation notebook (feature engineering + model training).
- `transformer_gan.py`: Generator/discriminator definitions and GAN training helpers.
- `variables.py`: Central paths and constants.
- `DL_Project.pdf`: Detailed write-up of methodology and results.

## Notes

- This folder does not include the actual EEG dataset files.
- If folder names or paths differ on your machine, update paths in `variables.py`.
