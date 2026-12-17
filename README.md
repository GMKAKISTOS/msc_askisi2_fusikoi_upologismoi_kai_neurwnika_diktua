# MLP vs. SVM for Handwritten Digit Recognition

Assignment 2 for the MSc course **MCDA201: Natural Computing and Neural Networks** (Φυσικοί υπολογισμοί και νευρωνικά δίκτυα).

The project compares a multilayer perceptron (MLP), a linear SVM and an RBF SVM on the same test images, looks at which digits each model confuses, and measures the effect of feature scaling.

## Dataset

[`sklearn.datasets.load_digits`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html): 1,797 grayscale 8×8 images of digits 0–9, with 64 intensity features in the range [0, 16]. It ships with scikit-learn, so no separate download is needed.

## Method

- Stratified 80/20 train/test split (1,437 / 360 images), `random_state=42`
- The same stratified 5-fold cross-validation for all models
- `Pipeline` of `StandardScaler` and classifier, so scaling is fitted only on each fold’s training part
- `GridSearchCV` optimising macro-F1, then refitting on the full training set

| Model | Search grid |
|---|---|
| Linear SVM | `C` ∈ {0.1, 1, 10} |
| RBF SVM | `C` ∈ {0.1, 1, 10}, `gamma` ∈ {`scale`, 0.001, 0.01} |
| MLP | `hidden_layer_sizes` ∈ {(32,), (64,), (64, 32)}, `alpha` ∈ {0.001, 0.01} |

The MLP uses ReLU, Adam and `max_iter=500`.

## Results

| Model | Selected parameters | CV macro-F1 (mean ± std) | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| Linear SVM | `C=0.1` | 0.9797 ± 0.0039 | 0.9833 | 0.9831 |
| RBF SVM | `C=1`, `gamma=scale` | 0.9812 ± 0.0059 | 0.9750 | 0.9748 |
| MLP | `(64,)`, `alpha=0.001` | 0.9806 ± 0.0116 | 0.9806 | 0.9803 |

- The RBF SVM ranks first in cross-validation but last on the test set.
- The differences amount to only a few test images, so a single split does not establish a clear winner.
- Digit 8 has the lowest MLP test F1 (0.941).

### Effect of scaling

Mean macro-F1 difference (scaled minus unscaled) over the five training folds, with the selected hyperparameters held fixed:

| Model | Mean difference | Per fold |
|---|---|---|
| RBF SVM | −0.0069 | Unscaled was higher in all 5 folds |
| MLP | +0.0098 | Scaled was higher in 4 of 5 folds |

## Repository structure

```
.
├── README.md
└── askisi2_teliko/
    ├── askisi2.pdf     # Assignment brief (Greek)
    ├── sample.ipynb    # Code and saved outputs
    ├── anafora.pdf     # Technical report (Greek)
    ├── anafora.docx    # Editable version of the report
    └── link.txt        # Google Colab link
```

## How to run

**Google Colab:** open the [shared notebook](https://colab.research.google.com/drive/1DZ6UeUMuPVGQclpxwpGtxem_1gZdhT9h?usp=sharing) and select **Runtime → Run all**. A CPU runtime is enough.

**Locally:**

```bash
git clone https://github.com/GMKAKISTOS/msc_askisi2_fusikoi_upologismoi_kai_neurwnika_diktua.git
cd msc_askisi2_fusikoi_upologismoi_kai_neurwnika_diktua
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook askisi2_teliko/sample.ipynb
```

The saved results were produced with Python 3.14.0 and scikit-learn 1.10.0. Other versions may give slightly different numbers.

## Authorship

Author as named in the report: Παναγιώτης Χρονόπουλος (Panagiotis Chronopoulos).

Course instructors: Michael N. Vrahatis and Sotiris B. Kotsiantis.
