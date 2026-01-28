# ML Techniques for Gender Identification

## Overview
This project addresses a **binary gender identification** task using classical machine learning techniques.
Several generative and discriminative models are implemented and compared; the complete set of experiments
is documented in the notebook `notebook_MPLR.ipynb`.

## Project structure
- `code/models`: implementations of the classification models.
- `code/scripts`: scripts for the various labs/experiments runnable from the CLI.
- `code/main.py`: interactive runner that lists labs and saves output to `code/results`.
- `code/data`: dataset files (`trainData.txt`, `evalData.txt`).
- `code/dataset`: dataset loader and utilities.
- `code/preprocessing`: preprocessing (e.g., LDA/PCA).
- `code/training`, `code/testing`: training and evaluation logic.
- `code/figures`, `code/graphics`: plots and visualizations.
- `code/results`, `code/scores`: saved results and scores.
- `code/constants.py`: parameters and selected best hyperparameters.
- `notebook_MPLR.ipynb`: all experiments and analyses.

## Implemented models (in `code/models`)
- **Gaussian models**: MVG, Naive Bayes Gaussian, Tied Gaussian.
- **LDA classifier**.
- **Logistic Regression**: linear and quadratic.
- **SVM**: linear, polynomial, RBF.
- **GMM**: full and diagonal.

## Dataset
Files in `code/data` are CSV with `,` as delimiter.
The last column is the class label (0/1) for the binary task.

## Run
From the project root:

```bash
python code/main.py
```

The runner lists available labs in `code/scripts`, executes the selected one, and saves output in `code/results`.

For the full experimental analysis (curves, metrics, comparisons), open:
- `notebook_MPLR.ipynb`

## Requirements
- Python 3.12+
- Core libraries: `numpy`, `scipy`, `matplotlib`
- Optional for plotting/analysis: `pandas`, `seaborn`, `scikit-learn`
