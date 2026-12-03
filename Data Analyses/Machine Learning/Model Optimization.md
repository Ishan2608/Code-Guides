# Module: Model Optimization in Machine Learning

## Table of Contents

1. [Encoding Discrete Variables](#1-encoding-discrete-variables)
2. [Cross-Validation](#2-cross-validation)
3. [Hyperparameter Search using Cross-Validation](#3-hyperparameter-search-using-cross-validation)
4. [Regularization](#4-regularization)
5. [Feature Selection & Importance](#5-feature-selection--importance)
6. [Boosting](#6-boosting)
7. [Pipelines](#7-pipelines)
8. [Saving & Loading Models](#8-saving--loading-models)
9. [Evaluation Metrics & Model Comparison](#9-evaluation-metrics--model-comparison)

---

## 1. Encoding Discrete Variables

### 1.1 What Are Discrete (Categorical) Variables?

A **discrete variable** is one that takes values from a finite, countable set — values like `"red"`, `"blue"`, `"green"`, or `"small"`, `"medium"`, `"large"`. Machine learning algorithms, at their mathematical core, operate on numbers. A model cannot compute a gradient or measure a distance with the string `"blue"`. Encoding is the act of **translating categorical values into numeric representations** in a principled way that preserves (or reveals) the structure the model needs.

The choice of encoding is not arbitrary — it directly affects what relationships the model can learn, the dimensionality of the feature space, and the susceptibility to bias.

---

### 1.2 Types of Encodings

#### 1.2.1 Label Encoding

**Definition:** Assigns each unique category an integer. Categories are mapped to `{0, 1, 2, ..., n-1}`.

**When to use:** Appropriate for **ordinal** variables — those with a meaningful, natural order (e.g., `low < medium < high`). Using it on nominal variables implicitly tells the model that `"blue" > "red"`, which is meaningless and harmful.

**Properties of `LabelEncoder`:**

| Property / Method | Description |
|---|---|
| `.classes_` | Array of unique class labels found during `fit()` |
| `.fit(y)` | Learns the mapping from categories to integers |
| `.transform(y)` | Applies learned mapping to new data |
| `.inverse_transform(y)` | Converts integers back to original labels |

```python
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# Ordinal variable: size has a meaningful order
sizes = ['small', 'large', 'medium', 'small', 'large', 'medium', 'large']

le = LabelEncoder()
encoded = le.fit_transform(sizes)

print("Classes learned:", le.classes_)
# Output: ['large' 'medium' 'small']

print("Encoded values:", encoded)
# Output: [2 0 1 2 0 1 0]

print("Decoded back:", le.inverse_transform(encoded))
# Output: ['small' 'large' 'medium' 'small' 'large' 'medium' 'large']
```

> ⚠️ **Pitfall:** `LabelEncoder` sorts classes alphabetically, so `large=0, medium=1, small=2` — which is the *reverse* of the natural order. For true ordinal encoding with a custom order, use `OrdinalEncoder`.

##### Note on Method Calling

`LabelEncoder` is designed for 1D input. Do **not** wrap the column in double brackets.

```python
le.fit_transform(df['col'])    # ✅ Correct — 1D Series
le.fit_transform(df[['col']]) # ❌ Incorrect — will raise an error
```

---

#### 1.2.2 Ordinal Encoding

**Definition:** Similar to label encoding, but you explicitly define the order of categories. This gives you full control over which integer maps to which category.

**Properties of `OrdinalEncoder`:**

| Property / Method | Description |
|---|---|
| `.categories_` | List of arrays — one array of category values per feature |
| `.fit(X)` | Learns category mappings per feature column |
| `.transform(X)` | Encodes data using learned mappings |
| `categories` (init param) | Pass explicit ordered list of categories per feature |

```python
from sklearn.preprocessing import OrdinalEncoder
import numpy as np

# Define the correct order: small=0, medium=1, large=2
data = [['small'], ['large'], ['medium'], ['small'], ['large']]

oe = OrdinalEncoder(categories=[['small', 'medium', 'large']])
encoded = oe.fit_transform(data)

print("Ordinal encoded:\n", encoded)
# Output: [[0.] [2.] [1.] [0.] [2.]]

print("Categories:", oe.categories_)
# Output: [array(['small', 'medium', 'large'], dtype=object)]
```

##### Note on Method Calling

`OrdinalEncoder` expects a **2D array**. Always use double brackets when passing a single column from a DataFrame.

```python
oe.fit_transform(df[['col']])  # ✅ Correct — 2D (n, 1)
oe.fit_transform(df['col'])    # ❌ Incorrect — 1D will raise an error
```

---

#### 1.2.3 One-Hot Encoding

**Definition:** Creates one new binary column per unique category. For a sample, the column corresponding to its category is set to `1`, and all others are set to `0`. The resulting representation is called a **one-hot vector**.

**When to use:** The standard choice for **nominal** (unordered) categorical variables. It makes no assumption about category ordering.

**The Dummy Variable Trap:** If you have `k` categories and create `k` binary columns, the last column is perfectly determined by the others (they always sum to 1). This causes **multicollinearity**. Drop one column using `drop='first'` to avoid this — especially for linear models.

**Properties of `OneHotEncoder`:**

| Property / Method | Description |
|---|---|
| `.categories_` | List of arrays of unique categories per feature |
| `.feature_names_in_` | Names of input features (if DataFrame used) |
| `get_feature_names_out()` | Returns the generated output column names |
| `drop` (init param) | `'first'` drops first category to avoid collinearity |
| `sparse_output` (init param) | If `True`, returns a sparse matrix (memory efficient) |
| `handle_unknown` (init param) | `'ignore'` or `'error'` for unseen categories at transform time |

```python
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

df = pd.DataFrame({'color': ['red', 'blue', 'green', 'blue', 'red']})

ohe = OneHotEncoder(drop='first', sparse_output=False)
encoded = ohe.fit_transform(df[['color']])

feature_names = ohe.get_feature_names_out(['color'])
encoded_df = pd.DataFrame(encoded, columns=feature_names)

print(encoded_df)
#    color_green  color_red
# 0          0.0        1.0
# 1          0.0        0.0    <- 'blue' is the dropped reference
# 2          1.0        0.0
# 3          0.0        0.0
# 4          0.0        1.0
```

##### Note on Method Calling

`OneHotEncoder` expects a **2D array**. Always use double brackets for a single column.

```python
ohe.fit_transform(df[['col']])  # ✅ Correct — 2D (n, 1)
ohe.fit_transform(df['col'])    # ❌ Incorrect — 1D will raise an error
```

---

#### 1.2.4 Target Encoding (Mean Encoding)

**Definition:** Replaces each category with the **mean of the target variable** for samples belonging to that category. For example, if 70% of orders from `"California"` were fraudulent, the state "California" gets encoded as `0.70`.

**When to use:** Powerful for high-cardinality categorical variables (e.g., zip codes, product IDs) where one-hot encoding would explode dimensionality. However, it **leaks target information** and must be applied carefully using cross-validation folds to avoid overfitting (a technique known as *leave-one-out* encoding).

```python
# Using category_encoders library: pip install category_encoders
import category_encoders as ce
from sklearn.datasets import fetch_openml
import pandas as pd

# Synthetic example
df = pd.DataFrame({
    'city':   ['NY', 'LA', 'NY', 'SF', 'LA', 'NY', 'SF'],
    'target': [  1,    0,    1,    0,    1,    0,    1  ]
})

encoder = ce.TargetEncoder(cols=['city'])
encoder.fit(df['city'], df['target'])
df['city_encoded'] = encoder.transform(df['city'])

print(df)
#   city  target  city_encoded
# 0   NY       1      0.666667   (2 out of 3 NY rows are target=1)
# 1   LA       0      0.500000
# 2   NY       1      0.666667
# 3   SF       0      0.500000
# 4   LA       1      0.500000
# ...
```

##### Note on Method Calling

`category_encoders.TargetEncoder` accepts a **1D Series** directly. The target `y` is passed as a separate argument to `fit()`.

```python
encoder.fit(df['col'], y)          # ✅ Correct — 1D Series + target
encoder.transform(df['col'])       # ✅ Correct — 1D Series
```

---

#### 1.2.5 Binary Encoding

**Definition:** First applies label encoding, then converts the integer to binary, and splits each binary digit into its own column. This produces `log2(k)` columns for `k` categories — far fewer than one-hot's `k` columns.

**When to use:** A compromise between label encoding (too few columns, introduces false order) and one-hot encoding (too many columns for high cardinality). Good for moderate-to-high cardinality with tree-based models.

```python
import category_encoders as ce
import pandas as pd

df = pd.DataFrame({'brand': ['Nike', 'Adidas', 'Puma', 'Reebok', 'Nike', 'Adidas']})

be = ce.BinaryEncoder(cols=['brand'])
encoded = be.fit_transform(df)
print(encoded)
#    brand_0  brand_1  brand_2
# 0        0        0        1
# 1        0        1        0
# 2        0        1        1
# 3        1        0        0
# 4        0        0        1
# 5        0        1        0
```

##### Note on Method Calling

`category_encoders.BinaryEncoder` accepts the **full DataFrame** with the column name specified via `cols`. It handles 1D and 2D input without issue.

```python
be = ce.BinaryEncoder(cols=['col'])
be.fit_transform(df)        # ✅ Correct — pass full DataFrame
be.fit_transform(df['col']) # ✅ Also works — 1D Series accepted
```

---

#### 1.2.6 Frequency / Count Encoding

**Definition:** Replaces each category with how frequently it appears in the dataset (either as a raw count or as a proportion). Intuitively, rare categories get small values; common categories get large values.

```python
import pandas as pd

df = pd.DataFrame({'country': ['USA', 'India', 'USA', 'UK', 'India', 'USA', 'UK', 'India']})

freq_map = df['country'].value_counts(normalize=True)  # proportions
df['country_freq'] = df['country'].map(freq_map)

print(df)
#   country  country_freq
# 0     USA         0.375
# 1   India         0.375
# 2     USA         0.375
# 3      UK         0.250
# ...
```

##### Note on Method Calling

Frequency encoding is manual — it uses native pandas methods on a **1D Series**. No double brackets needed.

```python
freq_map = df['col'].value_counts(normalize=True)  # ✅ 1D Series
df['col_freq'] = df['col'].map(freq_map)           # ✅ 1D mapping
```

---

### 1.3 Summary: Which Encoding to Choose?

| Encoding | Variable Type | Cardinality | Pros | Cons |
|---|---|---|---|---|
| Label | Ordinal | Any | Simple | Assumes order; bad for nominal |
| Ordinal | Ordinal | Any | Custom order control | Manual definition needed |
| One-Hot | Nominal | Low–Medium | No false ordering | High dimensionality |
| Target | Nominal | High | Compact, informative | Risk of target leakage |
| Binary | Nominal | Medium–High | Compact | Less interpretable |
| Frequency | Nominal | High | Simple, compact | Ignores target signal |

---

## 2. Cross-Validation

### 2.1 The Problem It Solves

When you train a model and evaluate it on the same data, you get an **optimistic and deceptive estimate** of real-world performance — the model has already "seen" the answers. Splitting into a fixed train/test set is better, but a single split is fragile: the estimate depends heavily on *which* samples happened to land in the test set.

**Cross-Validation (CV)** is a resampling technique that systematically partitions the dataset into training and validation subsets multiple times, trains a model on each partition, and aggregates the performance scores. The result is a **more robust, less biased estimate of generalization error**, along with a measure of its variance.

---

### 2.2 `cross_val_score` — The Unified API

Every CV type in scikit-learn follows the same calling convention. You instantiate a splitter object and pass it to `cross_val_score` as the `cv` argument. The function handles all training, scoring, and aggregation internally.

```python
splitter = SomeCVClass(...)
scores   = cross_val_score(model, X, y, cv=splitter, scoring='accuracy')
print(f"Mean: {scores.mean():.4f} ± {scores.std():.4f}")
```

This pattern is identical for every CV type covered below — only the splitter class and its parameters change.

**Parameters of `cross_val_score`:**

| Parameter | Description |
|---|---|
| `estimator` | Any scikit-learn compatible model |
| `X` | Feature matrix |
| `y` | Target vector |
| `cv` | A splitter object or integer (integer defaults to `StratifiedKFold` for classifiers, `KFold` for regressors) |
| `scoring` | Metric string e.g. `'accuracy'`, `'r2'`, `'f1'`, `'roc_auc'` |
| `groups` | Group labels — required only for group-aware splitters |
| `n_jobs` | Parallel workers; `-1` uses all CPU cores |
| **Returns** | NumPy array of scores — one value per fold |

> A **small standard deviation** across fold scores indicates a stable model. High variance warns of structural issues in the data or model.

---

### 2.3 Types of Cross-Validation

#### 2.3.1 K-Fold Cross-Validation

**Definition:** The dataset is divided into `k` equal (or near-equal) folds. The model is trained `k` times — each time using `k-1` folds for training and the remaining fold as validation. All samples are used for validation exactly once.

**Key parameters of `KFold`:**

| Parameter | Description |
|---|---|
| `n_splits` | Number of folds `k` (commonly 5 or 10) |
| `shuffle` | Whether to shuffle data before splitting |
| `random_state` | Seed for reproducibility (only when `shuffle=True`) |

```python
from sklearn.model_selection import KFold, cross_val_score
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge

X, y = load_diabetes(return_X_y=True)

kf     = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(Ridge(alpha=1.0), X, y, cv=kf, scoring='r2')

print(f"Mean R²: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

#### 2.3.2 Stratified K-Fold Cross-Validation

**Definition:** An extension of K-Fold that ensures each fold preserves the **same proportion of class labels** as the original dataset. This is critical for **imbalanced datasets** — without stratification, some folds might have very few (or zero) samples of a minority class.

**Key parameters of `StratifiedKFold`:**

| Parameter | Description |
|---|---|
| `n_splits` | Number of folds |
| `shuffle` | Whether to shuffle before splitting |
| `random_state` | Reproducibility seed |

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
import numpy as np

X, y = load_breast_cancer(return_X_y=True)
print("Class distribution:", np.bincount(y))  # e.g. [212, 357] — imbalanced

skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(SVC(kernel='rbf', C=1.0), X, y, cv=skf, scoring='f1')

print(f"Mean F1: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

#### 2.3.3 Leave-One-Out Cross-Validation (LOOCV)

**Definition:** An extreme case of K-Fold where `k = n` (number of samples). Each iteration uses a single sample as the validation set and all remaining `n-1` samples for training. Produces the **lowest bias** estimate of generalization error but is the most computationally expensive.

**When to use:** Only practical for **small datasets** (n < a few hundred).

**Properties of `LeaveOneOut`:**

| Property / Method | Description |
|---|---|
| `.get_n_splits(X)` | Returns `n` — the number of folds that will be run |

```python
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_iris

X, y   = load_iris(return_X_y=True)
X, y   = X[:50], y[:50]          # Subset for speed

loo    = LeaveOneOut()
scores = cross_val_score(KNeighborsClassifier(n_neighbors=3), X, y,
                         cv=loo, scoring='accuracy')

print(f"Folds run: {loo.get_n_splits(X)}")   # 50
print(f"LOOCV Accuracy: {scores.mean():.4f}")
```

---

#### 2.3.4 Repeated K-Fold

**Definition:** K-Fold is repeated `n_repeats` times, each time with a different random shuffling. This provides a **more stable and reliable performance estimate** at the cost of proportionally increased computation. Total model fits = `n_splits × n_repeats`.

**Key parameters of `RepeatedKFold`:**

| Parameter | Description |
|---|---|
| `n_splits` | Folds per repeat |
| `n_repeats` | How many times to repeat the full K-Fold |
| `random_state` | Reproducibility seed |

```python
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import load_wine

X, y = load_wine(return_X_y=True)

rkf    = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)  # 15 total fits
scores = cross_val_score(GradientBoostingClassifier(random_state=42),
                         X, y, cv=rkf, scoring='accuracy')

print(f"Fits: {len(scores)} | Mean: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

#### 2.3.5 Time Series Split (Walk-Forward Validation)

**Definition:** Designed for **temporal data** where shuffling would violate causal order. Training always uses past data, and validation uses future data — mimicking real deployment. Each subsequent fold expands the training window forward in time.

**Key parameters of `TimeSeriesSplit`:**

| Parameter | Description |
|---|---|
| `n_splits` | Number of splits |
| `max_train_size` | Optionally cap how much past data is used per fold |
| `gap` | Samples to exclude between train and test (simulates deployment lag) |

```python
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.linear_model import Ridge
import numpy as np

np.random.seed(42)
n  = 100
X  = np.arange(n).reshape(-1, 1)
y  = np.sin(np.linspace(0, 4 * np.pi, n)) + np.random.normal(0, 0.1, n)

tss    = TimeSeriesSplit(n_splits=5)
scores = cross_val_score(Ridge(), X, y, cv=tss, scoring='r2')

print(f"Mean R²: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

#### 2.3.6 Group K-Fold

**Definition:** Used when data contains **groups** (e.g., multiple readings from the same patient). Ensures all samples from a group appear in either training or validation — never both. This prevents **data leakage through group membership**.

The `groups` array is passed directly to `cross_val_score` via the `groups` parameter — no loop required.

```python
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
import numpy as np

np.random.seed(42)
X      = np.random.randn(20, 3)
y      = np.random.randint(0, 2, 20)
groups = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3, 3,
                   4, 4, 5, 5, 6, 6, 6, 7, 7, 8])  # e.g. patient IDs

gkf    = GroupKFold(n_splits=3)
scores = cross_val_score(RandomForestClassifier(random_state=42),
                         X, y, cv=gkf, groups=groups, scoring='accuracy')

print(f"Mean Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

## 3. Hyperparameter Search using Cross-Validation

### 3.1 What Are Hyperparameters?

**Hyperparameters** are settings that govern the learning process itself — they are set *before* training begins and are not learned from data. Examples include:
- The depth of a decision tree (`max_depth`)
- The regularization strength of a logistic regression (`C`)
- The learning rate of a neural network (`learning_rate`)

**Hyperparameter optimization** is the process of finding the combination of hyperparameter values that produces the best generalization performance. Cross-validation is the evaluation backbone of this search.

---

### 3.2 Grid Search CV

**Definition:** Exhaustively searches over every combination of a pre-specified hyperparameter grid. If you define 3 values for parameter A and 4 values for parameter B, it trains and evaluates `3 × 4 = 12` models (times `k` folds).

**Properties of `GridSearchCV`:**

| Property / Attribute | Description |
|---|---|
| `estimator` | Base model to tune |
| `param_grid` | Dict or list of dicts of hyperparameter names to candidate values |
| `cv` | Number of CV folds or splitter object |
| `scoring` | Metric to optimize |
| `n_jobs` | Parallel workers; `-1` = all cores |
| `refit` | If `True` (default), refits best model on entire dataset after search |
| `verbose` | Level of output verbosity (0=silent, 1–3 = increasing detail) |
| `.best_params_` | Dict of best hyperparameter combination found |
| `.best_score_` | Mean CV score of the best model |
| `.best_estimator_` | Fitted model with best parameters (when `refit=True`) |
| `.cv_results_` | Detailed dict of all results (scores, times, params per fold) |

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pandas as pd

X, y = load_wine(return_X_y=True)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth':    [None, 5, 10],
    'min_samples_split': [2, 5]
}

rf = RandomForestClassifier(random_state=42)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1,
    refit=True
)

grid_search.fit(X, y)

print("Best Parameters:", grid_search.best_params_)
print("Best CV Accuracy:", grid_search.best_score_.round(4))

# Inspect the full results as a DataFrame
results_df = pd.DataFrame(grid_search.cv_results_)
print(results_df[['params', 'mean_test_score', 'std_test_score']]
      .sort_values('mean_test_score', ascending=False).head(5))
```

---

### 3.3 Randomized Search CV

**Definition:** Instead of exhaustive enumeration, **randomly samples** a specified number of hyperparameter combinations from the defined distributions. This is **significantly faster** than Grid Search for large search spaces and often finds comparably good results — especially when only a few hyperparameters truly matter.

**Key difference:** You can specify **distributions** (e.g., `scipy.stats.uniform`) instead of discrete lists, enabling continuous search over real-valued hyperparameters.

**Properties of `RandomizedSearchCV`:**

| Property | Description |
|---|---|
| `param_distributions` | Dict mapping param names to distributions or lists |
| `n_iter` | Number of parameter settings to sample |
| All other props | Same as `GridSearchCV` |

```python
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import load_breast_cancer
from scipy.stats import uniform, randint
import numpy as np

X, y = load_breast_cancer(return_X_y=True)

param_dist = {
    'n_estimators':      randint(50, 300),       # integers in [50, 300)
    'learning_rate':     uniform(0.01, 0.29),    # floats in [0.01, 0.30)
    'max_depth':         randint(2, 8),
    'subsample':         uniform(0.6, 0.4),      # floats in [0.6, 1.0)
    'min_samples_split': randint(2, 10)
}

gb = GradientBoostingClassifier(random_state=42)

random_search = RandomizedSearchCV(
    estimator=gb,
    param_distributions=param_dist,
    n_iter=30,           # Sample 30 combinations
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

random_search.fit(X, y)

print("Best Parameters:", random_search.best_params_)
print("Best ROC-AUC:   ", random_search.best_score_.round(4))
```

---

### 3.4 Bayesian Optimization with `optuna`

**Definition:** Rather than random or exhaustive search, Bayesian optimization builds a **probabilistic surrogate model** of the objective function (CV score vs. hyperparameters). It uses past evaluation results to **intelligently choose the next hyperparameter combination** — focusing on regions of the search space likely to yield improvements.

**When to use:** When each model evaluation is expensive (e.g., deep learning, XGBoost on large data). Typically finds better results than random search in fewer iterations.

```python
# pip install optuna
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_wine
import numpy as np

optuna.logging.set_verbosity(optuna.logging.WARNING)

X, y = load_wine(return_X_y=True)

def objective(trial):
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 50, 300),
        'max_depth':         trial.suggest_int('max_depth', 2, 15),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'max_features':      trial.suggest_categorical('max_features', ['sqrt', 'log2']),
    }
    model = RandomForestClassifier(**params, random_state=42)
    score = cross_val_score(model, X, y, cv=5, scoring='accuracy').mean()
    return score

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)

print("Best trial value (accuracy):", study.best_value.round(4))
print("Best hyperparameters:       ", study.best_params)
```

---

## 4. Regularization

### 4.1 Why Regularization?

**Overfitting** occurs when a model learns the training data too precisely — including its noise — and fails to generalize. Regularization adds a **penalty term to the loss function** that discourages overly complex models (large coefficients), nudging the model toward simpler, more generalizable solutions.

The general penalized objective is:

```
Minimize: Loss(data) + λ × Penalty(weights)
```

where `λ` (also written `alpha` or `C⁻¹`) controls the strength of regularization.

---

### 4.2 L1 Regularization (Lasso)

**Penalty:** Sum of absolute values of coefficients: `λ Σ |wᵢ|`

**Effect:** L1 promotes **sparsity** — it drives many coefficients exactly to zero, effectively performing automatic feature selection. Useful when you suspect many features are irrelevant.

```python
from sklearn.linear_model import Lasso
from sklearn.datasets import load_diabetes
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import numpy as np

X, y = load_diabetes(return_X_y=True)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

lasso = Lasso(alpha=0.1)
lasso.fit(X_scaled, y)

print("Non-zero coefficients:",
      np.sum(lasso.coef_ != 0), "out of", len(lasso.coef_))
print("Coefficients:", lasso.coef_.round(3))
```

---

### 4.3 L2 Regularization (Ridge)

**Penalty:** Sum of squared coefficients: `λ Σ wᵢ²`

**Effect:** Shrinks all coefficients *toward* zero but rarely to *exactly* zero. Handles correlated features gracefully — it distributes weight among them rather than arbitrarily picking one.

```python
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
import numpy as np

X, y = load_diabetes(return_X_y=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# RidgeCV automatically selects alpha via cross-validation
alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
ridge_cv = RidgeCV(alphas=alphas, cv=5)
ridge_cv.fit(X_scaled, y)

print("Best alpha selected by CV:", ridge_cv.alpha_)
print("Coefficients:", ridge_cv.coef_.round(3))
```

---

### 4.4 Elastic Net (L1 + L2)

**Penalty:** Combines both L1 and L2: `λ [ρ Σ|wᵢ| + (1-ρ)/2 Σwᵢ²]`

**Effect:** Inherits feature selection from L1 while maintaining stability from L2. The mixing parameter `l1_ratio` (ρ) controls the balance.

```python
from sklearn.linear_model import ElasticNetCV
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)

enet_cv = ElasticNetCV(
    l1_ratio=[0.1, 0.5, 0.7, 0.9, 1.0],   # Grid over mixing ratios
    alphas=[0.001, 0.01, 0.1, 1.0],
    cv=5,
    random_state=42
)
enet_cv.fit(X_scaled, y)

print("Best alpha:", enet_cv.alpha_)
print("Best l1_ratio:", enet_cv.l1_ratio_)
print("Non-zero coefs:", (enet_cv.coef_ != 0).sum())
```

---

## 5. Feature Selection & Importance

### 5.1 Why Feature Selection?

Adding irrelevant or redundant features can hurt model performance (the **curse of dimensionality**), increase training time, and reduce interpretability. Feature selection identifies and retains only the most informative features.

---

### 5.2 Variance Threshold

Removes features with **near-zero variance** — they carry almost no information.

```python
from sklearn.feature_selection import VarianceThreshold
from sklearn.datasets import load_breast_cancer
import numpy as np

X, y = load_breast_cancer(return_X_y=True)
print("Original shape:", X.shape)

selector = VarianceThreshold(threshold=0.5)   # Remove if variance < 0.5
X_filtered = selector.fit_transform(X)
print("After variance filter:", X_filtered.shape)
print("Features retained:", selector.get_support().sum())
```

---

### 5.3 SelectKBest (Univariate Selection)

Scores each feature independently using a **statistical test** and selects the top `k`.

**Scoring functions:**

| Function | Use Case |
|---|---|
| `f_classif` | ANOVA F-test for classification |
| `f_regression` | F-test for regression |
| `chi2` | Chi-squared for non-negative features + classification |
| `mutual_info_classif` | Mutual information for classification |

```python
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.datasets import load_wine
import pandas as pd

X, y = load_wine(return_X_y=True)
feature_names = load_wine().feature_names

selector = SelectKBest(score_func=f_classif, k=7)
selector.fit(X, y)

scores = pd.DataFrame({
    'Feature': feature_names,
    'F-Score': selector.scores_.round(2),
    'p-value': selector.pvalues_.round(5),
    'Selected': selector.get_support()
}).sort_values('F-Score', ascending=False)

print(scores)
```

---

### 5.4 Feature Importance from Tree Models

Tree-based ensemble models (Random Forest, XGBoost) naturally compute **feature importances** — how much each feature contributed to reducing impurity across all trees.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
import pandas as pd
import numpy as np

X, y = load_breast_cancer(return_X_y=True)
feature_names = load_breast_cancer().feature_names

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X, y)

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

print("Top 10 most important features:")
print(importance_df.head(10).to_string(index=False))
```

---

### 5.5 Recursive Feature Elimination (RFE)

**Definition:** Trains a model, ranks features by importance, removes the least important, and repeats — recursively eliminating features until the desired number remains.

```python
from sklearn.feature_selection import RFECV
from sklearn.svm import SVC
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)

# RFECV selects optimal number of features via CV
rfe = RFECV(
    estimator=SVC(kernel='linear', C=1),
    step=1,
    cv=5,
    scoring='accuracy',
    min_features_to_select=5
)
rfe.fit(X_scaled, y)

print("Optimal feature count:", rfe.n_features_)
print("Selected features:", load_breast_cancer().feature_names[rfe.support_])
```

---

## 6. Boosting

### 6.1 The Core Idea

**Boosting** is an **ensemble learning strategy** that constructs a strong predictive model by sequentially combining many weak learners (typically shallow decision trees). Each learner is trained to correct the errors of its predecessor. Unlike bagging (e.g., Random Forest), which trains learners independently in parallel, boosting is inherently **sequential and adaptive**.

The intuition: imagine a student who, after each exam, studies specifically the questions they got wrong. Over time, they improve precisely where they were previously weakest.

---

### 6.2 AdaBoost (Adaptive Boosting)

**Definition:** The first major boosting algorithm. After each round, it **increases the weight** of misclassified samples so that subsequent learners focus more on them. Final predictions are a weighted vote of all learners.

**Properties of `AdaBoostClassifier`:**

| Parameter | Description |
|---|---|
| `estimator` | Base learner (default: `DecisionTreeClassifier(max_depth=1)`) |
| `n_estimators` | Number of boosting rounds |
| `learning_rate` | Shrinks each tree's contribution; trades off with `n_estimators` |
| `algorithm` | `'SAMME'` (discrete) or `'SAMME.R'` (real-valued, often better) |
| `.estimator_weights_` | Array of weights assigned to each tree |
| `.estimator_errors_` | Training error of each tree |
| `.feature_importances_` | Aggregate feature importances |

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score

X, y = load_wine(return_X_y=True)

ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=2),
    n_estimators=100,
    learning_rate=0.5,
    random_state=42,
    algorithm='SAMME'
)

scores = cross_val_score(ada, X, y, cv=5, scoring='accuracy')
print(f"AdaBoost CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

### 6.3 Gradient Boosting (GBM)

**Definition:** Frames boosting as **gradient descent in function space**. Each new tree is fit to the **negative gradient** (residuals) of the loss function — directly correcting the current ensemble's errors in a principled, mathematical way. Supports custom loss functions (log loss, MSE, MAE, etc.).

**Properties of `GradientBoostingClassifier`:**

| Parameter | Description |
|---|---|
| `n_estimators` | Number of boosting stages |
| `learning_rate` | Shrinkage applied to each tree's contribution |
| `max_depth` | Depth of individual trees (typically 3–5 for GBM) |
| `subsample` | Fraction of samples per tree (< 1.0 introduces stochastic boosting) |
| `min_samples_split` | Minimum samples to allow a split |
| `loss` | Loss function: `'log_loss'`, `'exponential'` (classification) |
| `.train_score_` | Array of training scores per iteration |
| `.feature_importances_` | Feature importances based on total impurity reduction |

```python
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import numpy as np

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

gb = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    min_samples_split=5,
    random_state=42
)

gb.fit(X_train, y_train)
print(f"Test Accuracy: {gb.score(X_test, y_test):.4f}")

# Examine how training score evolves with number of trees
from sklearn.metrics import log_loss
train_losses = [log_loss(y_train, p) for p in gb.staged_predict_proba(X_train)]
print(f"Loss at tree 1:   {train_losses[0]:.4f}")
print(f"Loss at tree 100: {train_losses[99]:.4f}")
print(f"Loss at tree 200: {train_losses[199]:.4f}")
```

---

### 6.4 XGBoost (Extreme Gradient Boosting)

**Definition:** XGBoost is an optimized, highly engineered implementation of gradient boosted trees designed for **speed and performance**. It introduces several key innovations over vanilla GBM:

- **Regularization:** Adds L1 (alpha) and L2 (lambda) penalties directly to the tree structure's objective function
- **Second-order optimization:** Uses both first and second derivatives (Newton-Raphson step) for more accurate gradient descent
- **Tree pruning:** Grows trees to max depth and prunes backwards using a gain threshold (`gamma`)
- **Sparsity awareness:** Handles missing values natively by learning the optimal default direction at each split
- **Column (feature) subsampling:** Like Random Forest, samples features at tree or node level
- **System optimizations:** Cache-aware computation, out-of-core computation for large datasets, parallel tree construction

**Key XGBoost Parameters:**

| Parameter | Description |
|---|---|
| `n_estimators` | Number of boosting rounds |
| `learning_rate` (eta) | Step size shrinkage; lower = more conservative |
| `max_depth` | Max depth of each tree (typically 3–8) |
| `min_child_weight` | Minimum sum of instance weights in a leaf |
| `subsample` | Row subsampling per tree |
| `colsample_bytree` | Feature subsampling per tree |
| `colsample_bylevel` | Feature subsampling per tree level |
| `gamma` | Minimum loss reduction required to make a split |
| `reg_alpha` | L1 regularization on weights |
| `reg_lambda` | L2 regularization on weights |
| `objective` | Loss function: `'binary:logistic'`, `'multi:softmax'`, `'reg:squarederror'` |
| `eval_metric` | Metric for `eval_set`: `'logloss'`, `'error'`, `'auc'`, `'rmse'` |
| `early_stopping_rounds` | Stops if no improvement in N rounds on eval set |
| `scale_pos_weight` | Balances positive/negative classes (use `neg_count / pos_count`) |
| `tree_method` | `'hist'` (fast histogram), `'gpu_hist'` (GPU support) |

```python
# pip install xgboost
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
import numpy as np

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    objective='binary:logistic',
    eval_metric='logloss',
    early_stopping_rounds=20,
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

print(f"Best iteration:   {xgb_model.best_iteration}")
print(f"Best score (log loss): {xgb_model.best_score:.4f}")
print(f"\nTest Accuracy:    {xgb_model.score(X_test, y_test):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, xgb_model.predict(X_test)))
```

#### XGBoost with CV + Tuning

```python
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV
from sklearn.datasets import load_wine
from scipy.stats import uniform, randint

X, y = load_wine(return_X_y=True)

param_dist = {
    'n_estimators':      randint(100, 400),
    'learning_rate':     uniform(0.01, 0.19),
    'max_depth':         randint(3, 9),
    'min_child_weight':  randint(1, 7),
    'subsample':         uniform(0.6, 0.4),
    'colsample_bytree':  uniform(0.5, 0.5),
    'gamma':             uniform(0, 0.5),
    'reg_alpha':         uniform(0, 1),
}

xgb_clf = xgb.XGBClassifier(
    objective='multi:softmax',
    num_class=3,
    use_label_encoder=False,
    eval_metric='mlogloss',
    random_state=42,
    n_jobs=-1
)

rs = RandomizedSearchCV(
    xgb_clf, param_dist,
    n_iter=40,
    cv=5,
    scoring='accuracy',
    random_state=42,
    n_jobs=-1,
    verbose=0
)
rs.fit(X, y)

print("Best XGBoost Accuracy:", rs.best_score_.round(4))
print("Best Params:", rs.best_params_)
```

---

### 6.5 LightGBM

**Definition:** A gradient boosting framework developed by Microsoft that uses **leaf-wise tree growth** (best leaf first) instead of level-wise growth. This enables faster training and often better accuracy. Key features:

- **GOSS (Gradient-based One-Side Sampling):** Keeps samples with large gradients, randomly samples small-gradient samples — preserves important hard examples while reducing computation
- **EFB (Exclusive Feature Bundling):** Bundles mutually exclusive sparse features, reducing feature dimension
- Handles large datasets (millions of rows) efficiently

```python
# pip install lightgbm
import lightgbm as lgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score

X, y = load_breast_cancer(return_X_y=True)

lgb_model = lgb.LGBMClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    num_leaves=31,       # Controls tree complexity in leaf-wise growth
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    verbose=-1
)

scores = cross_val_score(lgb_model, X, y, cv=5, scoring='accuracy')
print(f"LightGBM CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

### 6.6 Boosting Algorithm Comparison

| Feature | AdaBoost | GBM | XGBoost | LightGBM |
|---|---|---|---|---|
| Tree growth | Level-wise | Level-wise | Level-wise | Leaf-wise |
| Regularization | None | None | L1 + L2 | L1 + L2 |
| Missing values | No native | No native | Native | Native |
| Speed | Slow | Moderate | Fast | Very Fast |
| GPU support | No | No | Yes | Yes |
| Categorical features | No | No | No | Native |

---

## 7. Pipelines

### 7.1 The Problem With Manual Workflows

In a typical ML workflow, data undergoes several transformations — scaling, encoding, imputation — before reaching the model. If you apply these transformations without discipline, you risk:

1. **Data leakage:** Fitting the scaler on the entire dataset (including test data) so that the test set's statistics influence the model
2. **Code fragility:** Forgetting to apply the same transformations at inference time
3. **Messy hyperparameter tuning:** Having to manually coordinate transforms and model parameters

A **Pipeline** chains preprocessing steps and a final estimator into a **single object** that behaves like any other scikit-learn estimator. It enforces correct train/test separation automatically.

---

### 7.2 Basic Pipeline

**Properties of `Pipeline`:**

| Property / Method | Description |
|---|---|
| `steps` | List of `(name, estimator)` tuples |
| `named_steps` | Dict-like access: `pipe.named_steps['scaler']` |
| `.fit(X, y)` | Calls `.fit_transform()` on all intermediate steps, then `.fit()` on the final estimator |
| `.predict(X)` | Calls `.transform()` through all steps, then `.predict()` on the final estimator |
| `.fit_transform(X, y)` | Available if all steps support it |
| `.score(X, y)` | Calls transforms then the final estimator's `.score()` |
| `.get_params()` | Returns all parameters, including nested: `'svc__C'` |
| `.set_params(**params)` | Sets parameters, including nested ones |

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipe = Pipeline(steps=[
    ('scaler',  StandardScaler()),     # Step 1: Normalize features
    ('pca',     PCA(n_components=10)), # Step 2: Dimensionality reduction
    ('svc',     SVC(C=1.0, kernel='rbf', probability=True))  # Step 3: Classifier
])

pipe.fit(X_train, y_train)
print(f"Test Accuracy: {pipe.score(X_test, y_test):.4f}")

# Access any step by name
print("PCA explained variance:", pipe.named_steps['pca'].explained_variance_ratio_.sum().round(4))
```

---

### 7.3 Pipeline with ColumnTransformer (Mixed Data Types)

Real datasets have both numerical and categorical columns that require different preprocessing. `ColumnTransformer` applies different transformers to different columns, and `Pipeline` orchestrates the full workflow.

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import pandas as pd
import numpy as np

# Simulate a mixed-type dataset (like Titanic)
np.random.seed(42)
n = 300
df = pd.DataFrame({
    'age':     np.random.normal(35, 12, n),
    'fare':    np.random.exponential(30, n),
    'pclass':  np.random.choice(['1st', '2nd', '3rd'], n),
    'sex':     np.random.choice(['male', 'female'], n),
    'survived': np.random.randint(0, 2, n)
})

# Introduce some missing values
df.loc[np.random.choice(n, 30, replace=False), 'age'] = np.nan
df.loc[np.random.choice(n, 10, replace=False), 'fare'] = np.nan

X = df.drop('survived', axis=1)
y = df['survived']

numeric_features = ['age', 'fare']
categorical_features = ['pclass', 'sex']

# Numeric pipeline: impute missing → scale
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])

# Categorical pipeline: impute missing → one-hot encode
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe',     OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Combine both pipelines
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_pipeline,     numeric_features),
    ('cat', categorical_pipeline, categorical_features)
])

# Full pipeline: preprocessing + model
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier',   RandomForestClassifier(n_estimators=100, random_state=42))
])

scores = cross_val_score(full_pipeline, X, y, cv=5, scoring='accuracy')
print(f"Pipeline CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

### 7.4 Pipeline + GridSearchCV

One of the most powerful features of pipelines is seamless integration with hyperparameter search. Parameters of steps within a pipeline are accessed using the naming convention `'stepname__parametername'`.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import load_wine

X, y = load_wine(return_X_y=True)

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svc',    SVC())
])

# Access nested parameters with double underscore: stepname__param
param_grid = {
    'svc__C':      [0.01, 0.1, 1, 10, 100],
    'svc__kernel': ['linear', 'rbf'],
    'svc__gamma':  ['scale', 'auto']
}

grid = GridSearchCV(pipe, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X, y)

print("Best params:", grid.best_params_)
print("Best CV accuracy:", grid.best_score_.round(4))
```

---

### 7.5 Custom Transformer in a Pipeline

You can write your own transformer by inheriting from `BaseEstimator` and `TransformerMixin`.

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
import numpy as np

class LogTransformer(BaseEstimator, TransformerMixin):
    """Applies log1p transformation to all features (useful for skewed data)."""

    def fit(self, X, y=None):
        return self   # Stateless transformer; nothing to learn

    def transform(self, X):
        return np.log1p(np.abs(X))   # log(1 + |x|) handles zeros and negatives

    def get_params(self, deep=True):
        return {}

X, y = load_iris(return_X_y=True)

pipe = Pipeline([
    ('log_transform', LogTransformer()),
    ('classifier',    LogisticRegression(max_iter=1000))
])

from sklearn.model_selection import cross_val_score
scores = cross_val_score(pipe, X, y, cv=5, scoring='accuracy')
print(f"Custom Pipeline CV Accuracy: {scores.mean():.4f}")
```

---

## 8. Saving & Loading Models

### 8.1 Why Model Persistence Matters

Training a well-tuned model — especially with a large dataset and extensive hyperparameter search — can take hours or days. **Model persistence** (serialization) lets you save the trained model to disk and load it later for inference, sharing, or deployment, without retraining.

---

### 8.2 `joblib` — The Recommended Method for scikit-learn

**Definition:** `joblib` is a library optimized for serializing Python objects that contain large NumPy arrays — which is precisely what most scikit-learn models are. It uses memory-mapped files and compression for efficiency.

**Key `joblib` functions:**

| Function | Description |
|---|---|
| `joblib.dump(obj, filename, compress=0)` | Saves an object to disk. `compress` in `[0–9]` (0=no compression, 3=good balance) |
| `joblib.load(filename)` | Loads and returns the saved object |

```python
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import numpy as np

# --- Train the model ---
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe = Pipeline([
    ('scaler',  StandardScaler()),
    ('rf',      RandomForestClassifier(n_estimators=200, random_state=42))
])
pipe.fit(X_train, y_train)
print(f"Test Accuracy before saving: {pipe.score(X_test, y_test):.4f}")

# --- Save ---
model_path = 'breast_cancer_pipeline.joblib'
joblib.dump(pipe, model_path, compress=3)
print(f"Model saved to: {model_path}")

# --- Load & verify ---
loaded_pipe = joblib.load(model_path)
print(f"Test Accuracy after loading: {loaded_pipe.score(X_test, y_test):.4f}")

# --- Inference on new data ---
new_sample = X_test[0:3]
predictions = loaded_pipe.predict(new_sample)
probabilities = loaded_pipe.predict_proba(new_sample)
print(f"Predictions:    {predictions}")
print(f"Probabilities:  {probabilities.round(3)}")
```

---

### 8.3 `pickle` — Python's Built-in Serializer

**Definition:** Python's native object serialization module. Works for any Python object. Generally suitable for scikit-learn models, but less efficient than `joblib` for large arrays.

> ⚠️ **Security Warning:** Never `pickle.load()` a file from an untrusted source. Pickle can execute arbitrary code upon loading.

```python
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X, y)

# Save
with open('logistic_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Load
with open('logistic_model.pkl', 'rb') as f:
    loaded_model = pickle.load(f)

print("Classes:", loaded_model.classes_)
print("Prediction:", loaded_model.predict(X[:3]))
```

---

### 8.4 XGBoost Native Format

XGBoost models can be saved in their own optimized binary format (`.ubj` or `.json`) which is **framework-independent** — useful for cross-language deployment (e.g., serving a Python-trained model in C++ or Java).

```python
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

# Save in XGBoost's binary format
model.save_model('xgb_model.ubj')

# Save as JSON (human-readable / cross-platform)
model.save_model('xgb_model.json')

# Load back
loaded_xgb = xgb.XGBClassifier()
loaded_xgb.load_model('xgb_model.ubj')

print(f"Accuracy after reload: {loaded_xgb.score(X_test, y_test):.4f}")
```

---

### 8.5 Model Versioning Best Practices

A saved model file alone is not enough for reliable reproducibility. Best practice is to **log metadata alongside the model**:

```python
import joblib
import json
from datetime import datetime
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score

X, y = load_wine(return_X_y=True)
model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42)
cv_score = cross_val_score(model, X, y, cv=5, scoring='accuracy').mean()
model.fit(X, y)

# Save model
joblib.dump(model, 'wine_gb_v1.joblib')

# Save metadata
metadata = {
    'model_type': type(model).__name__,
    'params': model.get_params(),
    'cv_accuracy': round(cv_score, 4),
    'trained_on': str(datetime.now()),
    'sklearn_version': '1.x',
    'dataset': 'wine (load_wine)',
    'n_samples': X.shape[0],
    'n_features': X.shape[1]
}

with open('wine_gb_v1_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2, default=str)

print("Saved model and metadata:")
print(json.dumps(metadata, indent=2, default=str))
```

---

## 9. Evaluation Metrics & Model Comparison

### 9.1 Why Accuracy Isn't Always Enough

A naive model that always predicts the majority class on a 95/5 imbalanced dataset achieves **95% accuracy** — without learning anything. Appropriate evaluation requires choosing metrics aligned with your **business objective** and **data distribution**.

---

### 9.2 Classification Metrics

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    'Accuracy':  accuracy_score(y_test, y_pred),
    'Precision': precision_score(y_test, y_pred),
    'Recall':    recall_score(y_test, y_pred),
    'F1 Score':  f1_score(y_test, y_pred),
    'ROC-AUC':   roc_auc_score(y_test, y_prob)
}

for name, value in metrics.items():
    print(f"  {name:<12}: {value:.4f}")

print("\nDetailed Report:\n", classification_report(y_test, y_pred,
      target_names=['malignant', 'benign']))
```

**Metric Guide:**

| Metric | Formula | When to Use |
|---|---|---|
| Accuracy | TP+TN / Total | Balanced classes |
| Precision | TP / (TP + FP) | Minimize false positives (spam detection) |
| Recall | TP / (TP + FN) | Minimize false negatives (disease detection) |
| F1 Score | 2 × P × R / (P+R) | Balance between P and R; imbalanced data |
| ROC-AUC | Area under ROC curve | Overall discriminative ability; threshold-independent |

---

### 9.3 Regression Metrics

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
import numpy as np

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"  MAE:  {mean_absolute_error(y_test, y_pred):.2f}")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
print(f"  R²:   {r2_score(y_test, y_pred):.4f}")
```

---

### 9.4 Comparing Multiple Models

```python
from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
import pandas as pd
import numpy as np

X, y = load_breast_cancer(return_X_y=True)

models = {
    'Logistic Regression': Pipeline([('sc', StandardScaler()),
                                     ('clf', LogisticRegression(max_iter=1000))]),
    'SVM (RBF)':           Pipeline([('sc', StandardScaler()),
                                     ('clf', SVC(C=10, probability=True))]),
    'Random Forest':        RandomForestClassifier(n_estimators=200, random_state=42),
    'Gradient Boosting':    GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                                                        random_state=42),
    'XGBoost':              xgb.XGBClassifier(n_estimators=150, learning_rate=0.05,
                                               use_label_encoder=False, eval_metric='logloss',
                                               random_state=42, verbosity=0),
}

results = []
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
    results.append({
        'Model': name,
        'ROC-AUC Mean': scores.mean().round(4),
        'ROC-AUC Std':  scores.std().round(4)
    })

results_df = pd.DataFrame(results).sort_values('ROC-AUC Mean', ascending=False)
print(results_df.to_string(index=False))
```


