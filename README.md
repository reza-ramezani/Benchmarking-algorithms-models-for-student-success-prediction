<div align="center">

# Benchmarking Machine-Learning Algorithms for Student Success Prediction

**Neural network · TensorFlow Decision Forests · XGBoost · k-Nearest Neighbours · Support Vector Machine**
on the UCI *Predict Students' Dropout and Academic Success* dataset

[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20%7C%20TF--DF-orange.svg)](https://www.tensorflow.org/decision_forests)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-brightgreen.svg)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-KNN%20%7C%20SVM%20%7C%20GridSearchCV-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/reza-ramezani/Benchmarking-algorithms-models-for-student-success-prediction/blob/main/notebooks/Determining_student_s_success_with_Neural_Network__Tensorflow_Decision_Forest__XGBoost__K_Nearest_Neighbour_and_Support_Vector_Machine_algorithms.ipynb)

[Overview](#overview) · [Dataset](#dataset) · [Exploratory analysis](#exploratory-data-analysis) · [Methods](#methodology) · [Results](#results) · [Discussion](#discussion) · [Limitations](#methodological-notes-and-limitations) · [Reproduce](#reproducibility) · [Cite](#citation)

</div>

---

## Overview

Early identification of students at risk of dropping out is a central goal of educational data mining. This repository benchmarks **five families of supervised learning algorithms** on a three-class student-outcome problem (**Dropout / Enrolled / Graduate**) and examines how two hyper-parameter search strategies (**Random Search** in TensorFlow Decision Forests and **Grid Search with 20-fold cross-validation** in scikit-learn) change each model's behaviour.

| | |
|---|---|
| **Task** | Multi-class classification of student outcome (Dropout, Enrolled, Graduate) |
| **Data** | 4,424 students × 36 features (UCI ML Repository, id 697) |
| **Models** | Dense neural network, gradient-boosted trees (TF-DF), XGBoost, KNN, SVM |
| **Tuning** | TF-DF `RandomSearch` (150 trials); scikit-learn `GridSearchCV` (cv = 20) for XGBoost, KNN and SVM |
| **Split** | Random 80 / 20 hold-out (3,539 train / 885 test) for the scikit-learn-style models |
| **Reported metrics** | Test accuracy, test mean squared error (MSE), cross-validated accuracy / MAE of the grid search, per-epoch training and validation accuracy, loss and MSE for the neural network |

### Research questions

1. Which algorithm family predicts student outcome best from enrolment, socio-economic, academic and macro-economic variables?
2. How much does hyper-parameter tuning (random vs. grid search) improve each model?
3. How do the models compare when evaluated side by side?

### Pipeline at a glance

```mermaid
flowchart LR
    A[(UCI dataset<br/>id 697<br/>4,424 x 36)] --> B[Exploratory analysis<br/>class balance - boxen plot - correlation heatmap]
    B --> C{Model-specific<br/>preprocessing}
    C -->|one-hot targets<br/>raw features| D[Neural network<br/>Dense 64-32-16-5-3]
    C -->|min-max scaling<br/>80/20 split| E[TF-DF gradient<br/>boosted trees]
    C -->|label-encoded<br/>80/20 split| F[XGBoost]
    C -->|label-encoded<br/>80/20 split| G[KNN]
    C -->|label-encoded<br/>80/20 split| H[SVM]
    E --> E2[Random Search<br/>150 trials]
    F --> F2[Grid Search<br/>81 configs x 20 folds]
    G --> G2[Grid Search<br/>96 configs x 20 folds]
    H --> H2[Grid Search<br/>24 configs x 20 folds]
    D --> I[Side-by-side comparison]
    E2 --> I
    F2 --> I
    G2 --> I
    H2 --> I
```

---

## Dataset

The data come from the UCI Machine Learning Repository, loaded programmatically with `ucimlrepo.fetch_ucirepo(id=697)`.

| Property | Value |
|---|---|
| Name | Predict Students' Dropout and Academic Success |
| Instances | 4,424 students (3,539 training / 885 test after the 80/20 split) |
| Features | 36 |
| Target | `Target` ∈ {Dropout, Enrolled, Graduate} |
| Source | Polytechnic Institute of Portalegre, Portugal (Realinho et al.) |
| Licence | CC BY 4.0 (see UCI page) |

Feature groups (per the dataset documentation): demographic data (e.g. marital status, nationality), socio-economic background (e.g. mother's and father's qualification and occupation), application information (application mode and order, course, attendance regime, previous qualification and grade), first- and second-semester curricular units (credited, enrolled, evaluated, approved, grade) and macro-economic indicators.

**Class balance.** The classes are imbalanced: *Graduate* is the largest class, *Dropout* the second, and *Enrolled* the smallest (pie chart below). Per the dataset documentation the counts are 2,209 / 1,421 / 794 (49.9 % / 32.1 % / 17.9 %).

---

## Exploratory data analysis

<table>
<tr>
<td align="center" width="33%"><b>Target distribution</b><br><img src="docs/figures/class_distribution.png" alt="Pie chart of the Graduate, Dropout and Enrolled classes" width="100%"></td>
<td align="center" width="33%"><b>Father's qualification by outcome</b><br><img src="docs/figures/fathers_qualification_boxen.png" alt="Boxen plot of father's qualification code by target class" width="100%"></td>
<td align="center" width="33%"><b>Feature correlation heatmap</b><br><img src="docs/figures/feature_correlation_heatmap.png" alt="Correlation heatmap of all features" width="100%"></td>
</tr>
</table>

* **Target distribution.** Graduates make up roughly half of the data and *Enrolled* students the smallest share, so plain accuracy can be dominated by the majority class.
* **Parental qualification.** The boxen plot compares the distribution of the *father's qualification* code across the three outcomes. The three distributions are visually very similar (the median code is slightly higher for *Dropout* than for *Graduate* and *Enrolled*), so this single variable has limited discriminative power on its own. The code is a categorical identifier treated numerically, so the plot is descriptive only.
* **Correlation structure.** The heatmap of pairwise correlations across all features (computed on the min–max-scaled data frame including the encoded target) is used to inspect redundancy. The first- and second-semester curricular-unit variables (credited, enrolled, evaluated, approved, grade) form a strongly correlated block, and the same quantities correlate across the two semesters. Against the label-encoded target (0 = Dropout, 1 = Enrolled, 2 = Graduate), the clearest positive associations are the *approved units* and *grade* variables of both semesters, followed by *tuition fees up to date* and *scholarship holder*; *debtor*, *age at enrolment* and *gender* show weaker negative associations. Correlation with an integer-coded nominal target is only a coarse indication.

<details>
<summary><b>Click to expand: full-resolution correlation heatmap</b></summary>

<p align="center"><img src="docs/figures/feature_correlation_heatmap.png" alt="Correlation heatmap" width="95%"></p>

</details>

---

## Methodology

### Preprocessing by model

| Model | Target encoding | Feature scaling | Data used |
|---|---|---|---|
| Neural network | One-hot (`OneHotEncoder`) → 3 outputs | none (raw features) | all 4,424 rows, 10 % held out as validation split (`validation_split=0.1`) |
| TF-DF gradient-boosted trees | `LabelEncoder` | min–max scaling to [0, 1] (applied to the data frame, including the target column) | random 80 / 20 split |
| XGBoost | `LabelEncoder` (integer 0–2) | none | random 80 / 20 split (3,539 / 885) |
| KNN | `LabelEncoder` | none | same split |
| SVM | `LabelEncoder` | none | same split |

### Models and tuning

| Model | Baseline | Tuning method | Search space | Budget |
|---|---|---|---|---|
| **Neural network** (Keras `Sequential`) | `Dense(64) → Dense(32) → Dense(16) → Dense(5) → Dense(3)`, Adam, categorical cross-entropy (`from_logits=True`), 150 epochs, metrics: accuracy and MSE | none | – | – |
| **TF-DF GradientBoostedTrees** | default hyper-parameters | `tfdf.tuner.RandomSearch` | `min_examples` ∈ {1,2,3,5,7,9,11}; `categorical_algorithm` ∈ {CART, RANDOM}; `growing_strategy` ∈ {LOCAL (`max_depth` ∈ {2,3,4,5,7,10}), BEST_FIRST_GLOBAL (`max_num_nodes` ∈ {16,32,48,64,90,128,256})}; `use_hessian_gain` ∈ {True, False}; `shrinkage` ∈ {0.02,0.05,0.07,0.10,0.15}; `num_candidate_attributes_ratio` ∈ {0.2,0.4,0.7,0.9,1.0} | 150 trials |
| **XGBoost** (`XGBClassifier`) | default | `GridSearchCV`, 20-fold CV, scoring = accuracy | `eta` ∈ {0.04, 0.07, 0.1}; `max_depth` ∈ {4, 6, 8}; `subsample` ∈ {0.5, 0.8, 1}; `lambda` ∈ {0.9, 1.3, 1.7} | 81 configs × 20 folds = 1,620 fits |
| **k-Nearest Neighbours** | default (k = 5) | `GridSearchCV`, 20-fold CV, scoring = accuracy | `n_neighbors` ∈ {2,3,4,5,7,9}; `weights` ∈ {uniform, distance}; `algorithm` ∈ {auto, ball_tree, kd_tree, brute}; `p` ∈ {2, 1} | 96 configs × 20 folds = 1,920 fits |
| **SVM** (`SVC`) | default (RBF) | `GridSearchCV`, 20-fold CV, scoring = negative mean absolute error | `C` ∈ {1, 2}; `kernel` ∈ {linear, poly, rbf, sigmoid}; `degree` ∈ {2, 3, 4} | 24 configs × 20 folds = 480 fits |

### Evaluation

* **Hold-out test set** (885 students): accuracy (TF-DF) and MSE between predicted and true integer class labels (TF-DF, XGBoost, KNN, SVM).
* **Cross-validation** (20 folds on the full data set): best CV accuracy (XGBoost, KNN) or best CV negative MAE (SVM) of the grid search.
* **Neural network**: per-epoch training / validation accuracy, loss and MSE logged with `CSVLogger`.

---

## Results

### Summary of all reported metrics

| Model | Setting | Test accuracy | Test MSE | Best CV score (grid search) | Best hyper-parameters |
|---|---|---:|---:|---:|---|
| Neural network | 150 epochs | – | – | – | final-epoch validation accuracy 0.6862, validation MSE 86.37 (÷100 → 0.8637 in the comparison table) |
| TF-DF GBT | default | **0.7345** | **0.0921** † | – | – |
| TF-DF GBT | Random Search, 150 trials | 0.7345 | 0.0921 † ‡ | – | selected by the TF-DF tuner |
| XGBoost | default | – | 0.3548 | – | – |
| XGBoost | Grid Search (cv = 20) | – | 0.3695 | accuracy **0.7835** | `eta=0.07`, `lambda=1.7`, `max_depth=8`, `subsample=0.8` |
| KNN | default (k = 5) | – | 0.8960 | – | – |
| KNN | Grid Search (cv = 20) | – | 0.7277 | accuracy 0.6707 | `n_neighbors=9`, `p=1`, `weights=distance`, `algorithm=auto` |
| SVM | default (RBF) | – | 1.5266 | – | – |
| SVM | Grid Search (cv = 20) | – | 0.4316 | neg. MAE −0.3036 | `C=2`, `kernel=linear`, `degree=2` |

† TF-DF's MSE is computed on the min–max-scaled target and the sklearn-style models' MSE on integer labels 0–2, so the two scales differ (see [limitations](#methodological-notes-and-limitations)).
‡ The "tuned" MSE in the notebook was evaluated on the *untuned* model object, hence the identical value.

### Side-by-side comparison (as reported in the notebook)

The notebook's comparison table collects one loss value per model (neural network: final-epoch validation MSE ÷ 100; all others: test MSE).

| Model | Loss |
|---|---:|
| Neural network | 0.8637 |
| TF-DF GBT, without tuning | 0.0921 |
| TF-DF GBT, with tuning | 0.0921 |
| XGBoost, without tuning | 0.3548 |
| XGBoost, with tuning | 0.3695 |
| KNN, without tuning | 0.8960 |
| KNN, with tuning | 0.7277 |
| SVM, without tuning | 1.5266 |
| SVM, with tuning | 0.4316 |

```mermaid
xychart-beta
    title "Reported loss per model (lower is better; scales differ, see notes)"
    x-axis ["NN", "TFDF", "TFDF tuned", "XGB", "XGB tuned", "KNN", "KNN tuned", "SVM", "SVM tuned"]
    y-axis "Loss" 0 --> 1.6
    bar [0.8637, 0.0921, 0.0921, 0.3548, 0.3695, 0.8960, 0.7277, 1.5266, 0.4316]
```

<p align="center"><img src="docs/figures/model_comparison_loss.png" alt="Bar chart of the loss of each model with and without tuning" width="62%"><br><em>Figure: original notebook output. <code>wot</code> = without tuning, <code>wt</code> = with tuning; TFDS = TensorFlow Decision Forests.</em></p>

### Effect of hyper-parameter tuning

| Model | Test MSE before | Test MSE after | Change |
|---|---:|---:|---:|
| XGBoost | 0.3548 | 0.3695 | +0.0147 (slightly worse) |
| KNN | 0.8960 | 0.7277 | −0.1683 (−18.8 %) |
| SVM | 1.5266 | 0.4316 | −1.0950 (−71.7 %) |
| TF-DF GBT | 0.0921 | 0.0921 | 0 (see ‡) |

### Neural network training

<details>
<summary><b>Click to expand: last 7 of 150 epochs (from <code>results.csv</code>)</b></summary>

| Epoch | Train accuracy | Train loss | Train MSE | Val accuracy | Val loss | Val MSE |
|---:|---:|---:|---:|---:|---:|---:|
| 143 | 0.7322 | 0.6676 | 106.77 | 0.6050 | 0.8625 | 297.34 |
| 144 | 0.7146 | 0.7123 | 325.21 | 0.7291 | 0.6563 | 68.95 |
| 145 | 0.7134 | 0.7175 | 133.21 | 0.7156 | 0.6630 | 32.83 |
| 146 | 0.7244 | 0.6653 | 82.37 | 0.6749 | 0.8375 | 55.82 |
| 147 | 0.6855 | 0.8113 | 484.03 | 0.6727 | 0.8389 | 34.18 |
| 148 | 0.7159 | 0.7207 | 101.45 | 0.7269 | 0.6472 | 58.07 |
| 149 | 0.7194 | 0.7068 | 385.95 | 0.6862 | 0.7411 | 86.37 |

</details>

Within the last seven epochs, training accuracy ranges from 0.686 to 0.732 and validation accuracy from 0.605 to 0.729. Validation accuracy fluctuates by more than ten points between epochs, which indicates an unstable optimisation (raw, unscaled inputs and an all-linear architecture, see below).

<details>
<summary><b>Click to expand: grid-search results in detail</b></summary>

| Model | Best CV score | Best parameters | Test MSE with best parameters |
|---|---:|---|---:|
| XGBoost | accuracy 0.7835 | `{eta: 0.07, lambda: 1.7, max_depth: 8, subsample: 0.8}` | 0.3695 |
| KNN | accuracy 0.6707 | `{algorithm: auto, n_neighbors: 9, p: 1, weights: distance}` | 0.7277 |
| SVM | neg. MAE −0.3036 | `{C: 2, degree: 2, kernel: linear}` | 0.4316 |

</details>

---

## Discussion

* **Tree ensembles are the strongest family.** Both gradient-boosted tree implementations achieve the lowest errors: TF-DF reaches 0.7345 test accuracy and XGBoost 0.7835 cross-validated accuracy (20-fold). KNN's best cross-validated accuracy (0.6707) is more than 11 points lower.
* **Distance-based models are very sensitive to configuration.** Tuning cuts the SVM's test MSE by about 72 % (RBF default → linear kernel with `C=2`) and KNN's by about 19 % (distance weighting, Manhattan distance, k = 9). Both models are trained on unscaled features, which likely accounts for much of their weak default behaviour.
* **Tuning does not always help.** XGBoost's default configuration already performs well; its grid-searched model scores marginally worse on the single hold-out split (0.3695 vs 0.3548), a difference within what a different random split could produce.
* **The neural network is not competitive in this configuration.** Its validation accuracy oscillates between roughly 0.60 and 0.73 in the final epochs, in line with the known advantage of tree ensembles on small tabular data sets, but also with a setup that has no non-linear activations or input scaling.
* **Taken together,** gradient-boosted trees are the recommended starting point for this data set, and a common evaluation protocol (below) is needed before drawing finer conclusions between the individual models.

---

## Methodological notes and limitations

Being explicit about the scope of this benchmark:

1. **Metrics are not on a common scale.** Test MSE on integer-coded classes (0 = Dropout, 1 = Enrolled, 2 = Graduate) treats an ordinal distance between nominal classes as meaningful, and TF-DF was trained on a min–max-scaled target, so its MSE (0.0921) is on a different scale from XGBoost, KNN and SVM. The neural network's value is a validation MSE on logits divided by 100. Accuracy, macro-F1 and per-class precision / recall on one shared test set are the appropriate comparison and are listed under *Planned improvements*.
2. **Tuned TF-DF MSE.** The "tuned" MSE was computed from the untuned model object, so only the accuracy (0.7345, identical to the baseline to four decimals) reflects the tuner's model.
3. **Hyper-parameter search on the full data set.** Grid searches were fitted on all rows (`GS.fit(x, y)`), including rows later used as the hold-out test set, so test errors of the tuned models are optimistic estimates of generalisation. A nested or train-only search avoids this.
4. **XGBoost `lambda`.** The tuned model was constructed with the keyword `lambda_`, which XGBoost reports as unused, so the searched `lambda=1.7` was not applied to the final model.
5. **Mixed grid-search scoring.** SVM tuning used negative mean absolute error whereas XGBoost and KNN used accuracy, so best CV scores are not directly comparable.
6. **Single random split, no seeds, no stratification.** All hold-out numbers come from one unseeded split; the small *Enrolled* class may be unevenly represented. Repeated or stratified cross-validation would give confidence intervals.
7. **Neural-network design.** All dense layers are linear (no activation functions) and the inputs are not scaled, so the network is effectively a linear model trained on raw features.
8. **No class-imbalance handling or interpretability analysis** (class weights, SHAP, feature importance) yet.

## Planned improvements

- [ ] Common protocol: stratified repeated *k*-fold, identical splits for all models, **accuracy, macro-F1, per-class precision / recall, confusion matrices**
- [ ] Nested cross-validation so tuning never sees evaluation data
- [ ] Standardise features for KNN / SVM / neural network; add non-linear activations
- [ ] Class weights or resampling for the *Enrolled* class
- [ ] Feature importance and SHAP for the best tree model
- [ ] Refactor the notebook into a tested Python package with YAML configs

---

## Reproducibility

```bash
git clone https://github.com/reza-ramezani/Benchmarking-algorithms-models-for-student-success-prediction.git
cd Benchmarking-algorithms-models-for-student-success-prediction
pip install ucimlrepo xgboost tensorflow_decision_forests scikit-learn pandas numpy matplotlib seaborn
jupyter notebook notebooks/
```

Or run directly in Google Colab with the badge above. The dataset is downloaded at run time through `ucimlrepo`. The notebook was executed on Python 3.10 (Colab) with XGBoost 2.0.2, NumPy 1.23.5 and SciPy 1.11.4; Random Search and the random split are unseeded, so exact numbers will vary slightly between runs.

### Repository layout

```
.
├── notebooks/        # analysis notebook with saved outputs
├── docs/figures/     # figures used in this README
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Citation

```bibtex
@software{ramezani_student_success_benchmark,
  author  = {Ramezani, Mohammadreza},
  title   = {Benchmarking algorithms and models for student success prediction},
  year    = {2026},
  url     = {https://github.com/reza-ramezani/Benchmarking-algorithms-models-for-student-success-prediction}
}
```

GitHub also renders a ready-made citation from [`CITATION.cff`](CITATION.cff).

**Dataset reference.** Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting student dropout and academic success. *Data, 7*(11), 146. https://doi.org/10.3390/data7110146

## License

Released under the [MIT License](LICENSE). The dataset is distributed by the UCI Machine Learning Repository under its own licence (CC BY 4.0).
