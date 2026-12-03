# Module: Feature Engineering and Selection

## Table of Contents

1. [What is Feature Engineering?](#1-what-is-feature-engineering)
2. [Handling Missing Values](#2-handling-missing-values)
3. [Feature Scaling and Normalization](#3-feature-scaling-and-normalization)
4. [Feature Transformation](#4-feature-transformation)
5. [Creating New Features](#5-creating-new-features)
6. [Handling Outliers](#6-handling-outliers)
7. [Feature Selection](#7-feature-selection)
8. [Dimensionality Reduction](#8-dimensionality-reduction)
9. [Feature Engineering for Dates and Text](#9-feature-engineering-for-dates-and-text)

---

## 1. What is Feature Engineering?

**Feature engineering** is the process of using domain knowledge and statistical techniques to transform raw data into a representation that better communicates the underlying patterns to a machine learning model. A model can only learn from what it is given — and a poorly represented dataset limits performance regardless of how sophisticated the algorithm is.

Feature engineering encompasses two complementary activities. **Feature engineering proper** involves constructing, transforming, or combining variables to expose structure that the model would otherwise struggle to discover on its own. **Feature selection** involves identifying and retaining only those variables that genuinely contribute to predictive power, discarding the rest to reduce noise and computational cost.

The practical impact of well-engineered features is often larger than the choice of model architecture. A linear model fed rich, well-crafted features can outperform a complex ensemble trained on raw, poorly-processed data.

---

## 2. Handling Missing Values

### 2.1 Why Missing Values Matter

Most real-world datasets contain missing values — recorded as `NaN`, `None`, empty strings, or sentinel values like `-1` or `9999`. The overwhelming majority of scikit-learn models cannot handle `NaN` natively and will raise an error. Beyond technical requirements, the strategy chosen to fill missing values directly affects what the model learns from that feature.

Missing data falls into three theoretical categories. **MCAR (Missing Completely At Random)** means the missingness is unrelated to any variable. **MAR (Missing At Random)** means missingness is related to other observed variables. **MNAR (Missing Not At Random)** means the missing value is related to the unobserved value itself — the most problematic case, as imputation introduces bias.

---

### 2.2 Simple Imputation

**Definition:** Replaces each missing value with a single statistic computed from the non-missing values of that column — the mean, median, or most frequent value.

**Properties of `SimpleImputer`:**

| Property / Parameter | Description |
|---|---|
| `strategy` | `'mean'`, `'median'`, `'most_frequent'`, or `'constant'` |
| `fill_value` | Value used when `strategy='constant'` |
| `missing_values` | What to treat as missing (default `np.nan`) |
| `.statistics_` | Array of per-feature imputed values learned during `fit()` |
| `.fit(X)` | Computes imputation statistics from training data |
| `.transform(X)` | Fills missing values using learned statistics |

```python
from sklearn.impute import SimpleImputer
from sklearn.datasets import load_diabetes
import numpy as np
import pandas as pd

X, y = load_diabetes(return_X_y=True)

# Artificially introduce missing values
rng = np.random.default_rng(42)
mask = rng.random(X.shape) < 0.1       # ~10% of values set to NaN
X_missing = X.copy().astype(float)
X_missing[mask] = np.nan

print(f"Missing values before: {np.isnan(X_missing).sum()}")

imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X_missing)

print(f"Missing values after:  {np.isnan(X_imputed).sum()}")
print(f"Learned medians (first 5): {imputer.statistics_[:5].round(4)}")
```

> **When to use which strategy:** Use `mean` for roughly symmetric distributions. Use `median` for skewed distributions or when outliers are present — the median is robust to extremes. Use `most_frequent` for categorical features. Use `constant` when the missingness itself carries information (e.g., filling with `0` or `"Unknown"`).

---

### 2.3 Multivariate Imputation (MICE)

**Definition:** Rather than imputing from a single column's statistics, **Multivariate Imputation by Chained Equations (MICE)** models each feature with missing values as a function of all other features. It iteratively refits imputation models for each feature, cycling through them until the imputed values converge. This produces more statistically valid imputations when features are correlated.

**Properties of `IterativeImputer`:**

| Property / Parameter | Description |
|---|---|
| `estimator` | Model used to predict missing values (default: `BayesianRidge`) |
| `max_iter` | Number of imputation cycles |
| `random_state` | Reproducibility seed |
| `initial_strategy` | How to initialize the first pass (`'mean'`, `'median'`, etc.) |
| `.imputation_sequence_` | Order in which features were imputed |

```python
from sklearn.experimental import enable_iterative_imputer  # must import first
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
import numpy as np

X, y = load_diabetes(return_X_y=True)
rng = np.random.default_rng(42)
X_missing = X.copy().astype(float)
X_missing[rng.random(X.shape) < 0.15] = np.nan

mice = IterativeImputer(
    estimator=BayesianRidge(),
    max_iter=10,
    random_state=42
)
X_imputed = mice.fit_transform(X_missing)

print(f"Missing after MICE: {np.isnan(X_imputed).sum()}")
```

---

### 2.4 KNN Imputation

**Definition:** For each missing value, finds the `k` nearest samples (based on Euclidean distance across non-missing features) and imputes using their mean. It is more locally adaptive than simple imputation but more computationally expensive.

**Properties of `KNNImputer`:**

| Property / Parameter | Description |
|---|---|
| `n_neighbors` | Number of nearest neighbors to use |
| `weights` | `'uniform'` (equal weight) or `'distance'` (closer neighbors weighted more) |
| `metric` | Distance metric (default: `'nan_euclidean'` — handles NaN in distance calc) |

```python
from sklearn.impute import KNNImputer
import numpy as np

X, y = load_diabetes(return_X_y=True)
rng = np.random.default_rng(42)
X_missing = X.copy().astype(float)
X_missing[rng.random(X.shape) < 0.1] = np.nan

knn_imp = KNNImputer(n_neighbors=5, weights='distance')
X_imputed = knn_imp.fit_transform(X_missing)

print(f"Missing after KNN imputation: {np.isnan(X_imputed).sum()}")
```

---

### 2.5 Missing Indicator

**Definition:** Rather than just filling missing values, a `MissingIndicator` adds a binary column per feature flagging whether the original value was missing. This preserves the information that a value was absent — which can itself be predictive (e.g., a missing income field may correlate with unemployment).

```python
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.pipeline import FeatureUnion
import numpy as np

X, y = load_diabetes(return_X_y=True)
X_missing = X.copy().astype(float)
X_missing[np.random.default_rng(42).random(X.shape) < 0.1] = np.nan

# Combine imputed values with missingness flags
union = FeatureUnion([
    ('imputed',   SimpleImputer(strategy='median')),
    ('indicator', MissingIndicator())
])

X_combined = union.fit_transform(X_missing)
print(f"Original features: {X.shape[1]}")
print(f"After adding indicators: {X_combined.shape[1]}")
```

---

## 3. Feature Scaling and Normalization

### 3.1 Why Scaling Matters

Many algorithms are sensitive to the **scale** of features. A feature measured in dollars (range: 0–100,000) will numerically dominate a feature measured in years (range: 0–80) in any distance-based or gradient-based computation. This is not because dollars are more important — it is an artifact of measurement units.

Algorithms that require scaling: linear/logistic regression, SVMs, KNN, PCA, gradient descent-based models, neural networks. Algorithms that do **not** require scaling: decision trees, random forests, gradient boosting (splits are rank-based, not magnitude-based).

---

### 3.2 StandardScaler (Z-score Normalization)

**Definition:** Transforms each feature to have **zero mean and unit variance**: `z = (x - μ) / σ`. The resulting distribution is centered at 0 with standard deviation 1. Does not bound values to a fixed range — outliers remain outliers, just rescaled.

**Properties of `StandardScaler`:**

| Property | Description |
|---|---|
| `.mean_` | Per-feature means computed during `fit()` |
| `.scale_` | Per-feature standard deviations |
| `.var_` | Per-feature variances |
| `with_mean` (param) | If `False`, skips centering — useful for sparse data |
| `with_std` (param) | If `False`, skips scaling |

```python
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_wine
import pandas as pd

X, y = load_wine(return_X_y=True)
feature_names = load_wine().feature_names

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

summary = pd.DataFrame({
    'Feature': feature_names,
    'Original Mean': X.mean(axis=0).round(3),
    'Scaled Mean':   X_scaled.mean(axis=0).round(3),
    'Scaled Std':    X_scaled.std(axis=0).round(3)
})
print(summary.to_string(index=False))
# Scaled Mean ≈ 0.0, Scaled Std ≈ 1.0 for all features
```

---

### 3.3 MinMaxScaler

**Definition:** Scales each feature to a fixed range, typically `[0, 1]`: `x' = (x - x_min) / (x_max - x_min)`. Preserves the shape of the original distribution exactly. However, it is highly sensitive to outliers — a single extreme value compresses all other values into a tiny range.

**Properties of `MinMaxScaler`:**

| Property | Description |
|---|---|
| `feature_range` (param) | Target range, default `(0, 1)` |
| `.data_min_` | Per-feature minimum seen during `fit()` |
| `.data_max_` | Per-feature maximum seen during `fit()` |
| `.data_range_` | Per-feature range (`max - min`) |
| `.scale_` | Per-feature scaling factor |

```python
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import load_wine

X, y = load_wine(return_X_y=True)

scaler = MinMaxScaler(feature_range=(0, 1))
X_scaled = scaler.fit_transform(X)

print(f"Min after scaling: {X_scaled.min(axis=0).round(3)}")   # all 0.0
print(f"Max after scaling: {X_scaled.max(axis=0).round(3)}")   # all 1.0
print(f"Data min (original): {scaler.data_min_[:4].round(3)}")
```

---

### 3.4 RobustScaler

**Definition:** Scales using the **median** and **interquartile range (IQR)** instead of mean and standard deviation: `x' = (x - median) / IQR`. Because the median and IQR are not influenced by extreme values, this scaler is **robust to outliers** — they are scaled but not allowed to dominate.

**Properties of `RobustScaler`:**

| Property | Description |
|---|---|
| `.center_` | Per-feature medians |
| `.scale_` | Per-feature IQRs |
| `quantile_range` (param) | Tuple defining IQR bounds, default `(25.0, 75.0)` |
| `with_centering` (param) | Whether to subtract the median |

```python
from sklearn.preprocessing import RobustScaler
from sklearn.datasets import load_diabetes
import numpy as np

X, y = load_diabetes(return_X_y=True)

# Inject outliers into first feature
X_outliers = X.copy()
X_outliers[[0, 5, 10], 0] = 9999

scaler = RobustScaler(quantile_range=(25.0, 75.0))
X_scaled = scaler.fit_transform(X_outliers)

print(f"Median used for centering (first 4): {scaler.center_[:4].round(4)}")
print(f"IQR used for scaling (first 4):      {scaler.scale_[:4].round(4)}")
```

---

### 3.5 Normalizer (Row-wise)

**Definition:** Unlike the above scalers which operate **column-wise** (per feature), `Normalizer` operates **row-wise** — it rescales each *sample* to have unit norm (`L1`, `L2`, or `max`). This is appropriate when the direction of a feature vector matters more than its magnitude, such as in text classification or cosine-similarity-based models.

```python
from sklearn.preprocessing import Normalizer
import numpy as np

X = np.array([[4.0, 3.0], [0.0, 5.0], [1.0, 1.0]])

l2_norm = Normalizer(norm='l2')
X_normalized = l2_norm.fit_transform(X)

print(X_normalized.round(4))
# Each row now has L2 norm = 1.0
print("Row norms:", np.linalg.norm(X_normalized, axis=1).round(4))
```

---

### 3.6 Scaler Comparison

| Scaler | Centers On | Scales By | Outlier Robust? | Output Range |
|---|---|---|---|---|
| `StandardScaler` | Mean | Std dev | ❌ No | Unbounded |
| `MinMaxScaler` | Min | Range | ❌ No | `[0, 1]` or custom |
| `RobustScaler` | Median | IQR | ✅ Yes | Unbounded |
| `Normalizer` | Per row | Row norm | ✅ Yes | Unit norm per row |

---

## 4. Feature Transformation

### 4.1 Log Transformation

**Definition:** Applies `log(x)` or `log(1 + x)` to a feature. This compresses large values, expands small ones, and converts multiplicative relationships into additive ones — making right-skewed distributions more symmetric and closer to Gaussian. Many algorithms (linear models, LDA) implicitly assume near-normal feature distributions.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)

# 'AveRooms' is heavily right-skewed
print("Skewness before log:", df['AveRooms'].skew().round(3))

df['AveRooms_log'] = np.log1p(df['AveRooms'])   # log(1+x) handles x=0
print("Skewness after log: ", df['AveRooms_log'].skew().round(3))
```

> **Rule of thumb:** Apply log transform when skewness > 1.0. Always use `log1p` rather than `log` to safely handle zero values.

---

### 4.2 Power Transformer (Box-Cox & Yeo-Johnson)

**Definition:** A family of parametric transformations that find the optimal power `λ` to make a feature as Gaussian as possible. **Box-Cox** requires strictly positive input. **Yeo-Johnson** handles zero and negative values and is generally preferred.

**Properties of `PowerTransformer`:**

| Property / Parameter | Description |
|---|---|
| `method` | `'yeo-johnson'` (default) or `'box-cox'` (positive values only) |
| `standardize` | If `True` (default), output is also zero-mean, unit-variance |
| `.lambdas_` | Optimal `λ` per feature found during `fit()` |

```python
from sklearn.preprocessing import PowerTransformer
from sklearn.datasets import load_diabetes
import numpy as np

X, y = load_diabetes(return_X_y=True)

pt = PowerTransformer(method='yeo-johnson', standardize=True)
X_transformed = pt.fit_transform(X)

print("Optimal lambdas per feature:", pt.lambdas_.round(3))
print("Mean after transform:", X_transformed.mean(axis=0).round(3))  # ≈ 0
print("Std after transform:",  X_transformed.std(axis=0).round(3))   # ≈ 1
```

---

### 4.3 Quantile Transformer

**Definition:** Maps each feature to a **uniform or normal distribution** by computing the empirical quantile function. It is non-parametric — it makes no assumption about the original distribution shape. Extremely effective at suppressing outliers since all values are mapped to a bounded output space.

**Properties of `QuantileTransformer`:**

| Property / Parameter | Description |
|---|---|
| `output_distribution` | `'uniform'` or `'normal'` |
| `n_quantiles` | Number of quantiles to compute (more = smoother mapping) |
| `random_state` | Seed for reproducibility |
| `.quantiles_` | The computed quantile reference matrix |

```python
from sklearn.preprocessing import QuantileTransformer
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)

qt = QuantileTransformer(output_distribution='normal', n_quantiles=100,
                          random_state=42)
X_transformed = qt.fit_transform(X)

print("Mean:", X_transformed.mean(axis=0).round(3))  # ≈ 0
print("Std: ", X_transformed.std(axis=0).round(3))   # ≈ 1
```

---

### 4.4 Polynomial Features

**Definition:** Generates all polynomial combinations of features up to a specified degree. For features `[a, b]` and degree 2, this produces `[1, a, b, a², ab, b²]`. This allows linear models to learn non-linear relationships without switching to a non-linear algorithm.

**Properties of `PolynomialFeatures`:**

| Property / Parameter | Description |
|---|---|
| `degree` | Maximum polynomial degree |
| `interaction_only` | If `True`, only cross-terms (no `a²`, `b²`) are generated |
| `include_bias` | If `True`, includes a column of ones (the bias / intercept term) |
| `.n_output_features_` | Number of features in output |
| `.get_feature_names_out()` | Returns names of generated features |
| `.powers_` | Array showing the exponent of each input feature per output feature |

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

X, y = load_diabetes(return_X_y=True)

# Compare linear vs polynomial ridge regression
linear_pipe = Pipeline([('model', Ridge())])
poly_pipe   = Pipeline([
    ('poly',  PolynomialFeatures(degree=2, include_bias=False)),
    ('model', Ridge())
])

linear_score = cross_val_score(linear_pipe, X, y, cv=5, scoring='r2').mean()
poly_score   = cross_val_score(poly_pipe,   X, y, cv=5, scoring='r2').mean()

print(f"Linear Ridge R²:     {linear_score:.4f}")
print(f"Polynomial Ridge R²: {poly_score:.4f}")

# Inspect generated feature names
pf = PolynomialFeatures(degree=2, include_bias=False)
pf.fit(X[:, :3])  # just first 3 features for readability
print("Generated features:", pf.get_feature_names_out(['a', 'b', 'c']))
```

> ⚠️ Degree-2 polynomials on `p` features produces `O(p²)` output features. For `p=10`, that is 65 features; for `p=100`, it is 5,151. Use with caution on high-dimensional data.

---

## 5. Creating New Features

### 5.1 Domain-Driven Feature Construction

**Definition:** Manually deriving new variables by applying domain knowledge — combining, rationing, or differencing existing features in ways that expose relationships meaningful to the problem. This is the most impactful and least automatable form of feature engineering.

```python
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)

# Domain insight: average occupancy per room is more meaningful than raw totals
df['RoomsPerHousehold']    = df['AveRooms'] / df['AveOccup']
df['BedroomRatio']         = df['AveBedrms'] / df['AveRooms']
df['PopulationDensity']    = df['Population'] / df['AveOccup']
df['HighDensityFlag']      = (df['Population'] > df['Population'].median()).astype(int)

print(df[['RoomsPerHousehold', 'BedroomRatio', 'PopulationDensity',
          'HighDensityFlag']].describe().round(3))
```

---

### 5.2 Binning (Discretization)

**Definition:** Converts a continuous numerical feature into discrete intervals (bins). This can help when a feature has a non-monotonic relationship with the target — binning allows a linear model to treat different ranges of the feature independently.

**Properties of `KBinsDiscretizer`:**

| Property / Parameter | Description |
|---|---|
| `n_bins` | Number of bins |
| `encode` | `'onehot'`, `'onehot-dense'`, or `'ordinal'` |
| `strategy` | `'uniform'` (equal-width), `'quantile'` (equal-frequency), `'kmeans'` |
| `.bin_edges_` | Array of bin boundary values per feature |
| `.n_bins_` | Actual number of bins used per feature |

```python
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.datasets import load_diabetes
import numpy as np

X, y = load_diabetes(return_X_y=True)

kbd = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
X_binned = kbd.fit_transform(X[:, [2]])   # Bin the 3rd feature (BMI)

print("Bin edges:", kbd.bin_edges_[0].round(3))
print("Unique bins assigned:", np.unique(X_binned))
```

---

### 5.3 Interaction Features (Manual)

**Definition:** Explicitly multiplying or combining two features to model their joint effect on the target. Unlike `PolynomialFeatures`, manual interaction gives you full control over which pairs to combine — avoiding the combinatorial explosion.

```python
import pandas as pd
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)

# Latitude × Longitude encodes geographic location as a single interaction
df['Lat_x_Long']     = df['Latitude'] * df['Longitude']

# Income × HouseAge: wealthy areas with newer houses
df['Income_x_Age']   = df['MedInc'] * df['HouseAge']

print(df[['Lat_x_Long', 'Income_x_Age']].describe().round(3))
```

---

## 6. Handling Outliers

### 6.1 What Are Outliers?

An **outlier** is a data point that deviates markedly from the rest of the distribution. Outliers can be genuine extreme values (a billionaire in an income survey), measurement errors, or data entry mistakes. Their impact depends on the model: tree-based models are largely robust to outliers in features; linear models, KNN, and PCA are highly sensitive.

---

### 6.2 Detection: IQR Method

**Definition:** Any value below `Q1 - 1.5 × IQR` or above `Q3 + 1.5 × IQR` is flagged as an outlier, where `IQR = Q3 - Q1`. This is a non-parametric, distribution-free rule.

```python
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
df = pd.DataFrame(X, columns=load_diabetes().feature_names)

def iqr_outlier_mask(series):
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR    = Q3 - Q1
    return (series < Q1 - 1.5 * IQR) | (series > Q3 + 1.5 * IQR)

outlier_counts = df.apply(iqr_outlier_mask).sum()
print("Outlier counts per feature:")
print(outlier_counts.to_string())
```

---

### 6.3 Detection: Isolation Forest

**Definition:** An ensemble anomaly detection algorithm that isolates outliers by randomly partitioning features. Outliers require fewer partitions to isolate (they are rare and different) and therefore receive lower anomaly scores. Returns `1` for inliers, `-1` for outliers.

**Properties of `IsolationForest`:**

| Property / Parameter | Description |
|---|---|
| `contamination` | Expected fraction of outliers in the dataset |
| `n_estimators` | Number of isolation trees |
| `max_samples` | Samples per tree; `'auto'` uses `min(256, n_samples)` |
| `random_state` | Reproducibility seed |
| `.decision_function(X)` | Returns anomaly score — lower = more anomalous |
| `.predict(X)` | Returns `1` (inlier) or `-1` (outlier) |

```python
from sklearn.ensemble import IsolationForest
from sklearn.datasets import load_diabetes
import numpy as np

X, y = load_diabetes(return_X_y=True)

iso = IsolationForest(contamination=0.05, n_estimators=100, random_state=42)
labels = iso.fit_predict(X)

n_outliers = (labels == -1).sum()
print(f"Outliers detected: {n_outliers} ({n_outliers/len(X)*100:.1f}%)")

X_clean = X[labels == 1]
y_clean = y[labels == 1]
print(f"Dataset size after removal: {X_clean.shape[0]} rows")
```

---

### 6.4 Winsorization (Capping)

**Definition:** Instead of removing outliers, **winsorization** clips values to a specified percentile boundary — extreme values are replaced by the boundary value. This retains the sample in the dataset while limiting its influence.

```python
import numpy as np
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)

def winsorize(X, lower=0.05, upper=0.95):
    X_w = X.copy()
    for col in range(X_w.shape[1]):
        lo = np.quantile(X_w[:, col], lower)
        hi = np.quantile(X_w[:, col], upper)
        X_w[:, col] = np.clip(X_w[:, col], lo, hi)
    return X_w

X_winsorized = winsorize(X, lower=0.05, upper=0.95)

print("Max before winsorization:", X[:, 0].max().round(4))
print("Max after  winsorization:", X_winsorized[:, 0].max().round(4))
```

---

## 7. Feature Selection

### 7.1 Why Select Features?

Adding more features does not always improve a model. Irrelevant features introduce noise and cause the model to fit spurious patterns. Redundant features inflate dimensionality without adding information, increasing training time and memory use. **Feature selection** is the principled removal of variables that do not contribute predictive value.

Feature selection methods fall into three families. **Filter methods** score features independently of any model using statistical tests. **Wrapper methods** evaluate feature subsets by actually training and scoring a model on them. **Embedded methods** perform selection as an intrinsic part of model training.

---

### 7.2 Filter Methods

#### 7.2.1 Variance Threshold

**Definition:** Removes features whose variance falls below a threshold. A feature that is nearly constant carries almost no information — its variance is approximately zero.

**Properties of `VarianceThreshold`:**

| Property / Parameter | Description |
|---|---|
| `threshold` | Features with variance ≤ this value are removed |
| `.variances_` | Array of computed variances per feature |
| `.get_support()` | Boolean mask of retained features |

```python
from sklearn.feature_selection import VarianceThreshold
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
print(f"Original:  {X.shape[1]} features")

vt = VarianceThreshold(threshold=0.1)
X_filtered = vt.fit_transform(X)

print(f"Retained:  {X_filtered.shape[1]} features")
print(f"Variances (first 5): {vt.variances_[:5].round(3)}")
```

---

#### 7.2.2 Univariate Statistical Tests — `SelectKBest`

**Definition:** Scores each feature independently using a statistical test against the target and retains the top `k` features. Fast and simple, but ignores interactions between features.

**Scoring functions:**

| Function | Task | Tests For |
|---|---|---|
| `f_classif` | Classification | Linear dependency via ANOVA F-test |
| `f_regression` | Regression | Linear correlation via F-test |
| `chi2` | Classification | Association (non-negative features only) |
| `mutual_info_classif` | Classification | Any dependency, including non-linear |
| `mutual_info_regression` | Regression | Any dependency, including non-linear |

**Properties of `SelectKBest`:**

| Property / Parameter | Description |
|---|---|
| `score_func` | Scoring function from the table above |
| `k` | Number of top features to select; `'all'` keeps all |
| `.scores_` | Array of scores per feature |
| `.pvalues_` | p-values per feature (where applicable) |
| `.get_support()` | Boolean mask of selected features |
| `get_feature_names_out()` | Names of selected features |

```python
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.datasets import load_wine
import pandas as pd

X, y = load_wine(return_X_y=True)
feature_names = load_wine().feature_names

selector = SelectKBest(score_func=f_classif, k=7)
selector.fit(X, y)

results = pd.DataFrame({
    'Feature':  feature_names,
    'F-Score':  selector.scores_.round(2),
    'p-value':  selector.pvalues_.round(5),
    'Selected': selector.get_support()
}).sort_values('F-Score', ascending=False)

print(results.to_string(index=False))
```

---

### 7.3 Wrapper Methods

#### 7.3.1 Recursive Feature Elimination (RFE)

**Definition:** Trains the model on all features, ranks them by importance (using `coef_` or `feature_importances_`), removes the least important, then repeats until the target number of features is reached. The process wraps the model — hence the name. `RFECV` extends this by selecting the optimal number of features automatically via cross-validation.

**Properties of `RFECV`:**

| Property / Parameter | Description |
|---|---|
| `estimator` | A model that exposes `coef_` or `feature_importances_` after fitting |
| `step` | Number (or fraction) of features to remove per iteration |
| `cv` | CV splitter or integer |
| `scoring` | Metric to optimize |
| `min_features_to_select` | Minimum features to retain |
| `.n_features_` | Optimal number of features selected |
| `.support_` | Boolean mask of selected features |
| `.ranking_` | Rank of each feature (1 = selected) |
| `.cv_results_` | Dict of scores across all feature counts |

```python
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
feature_names = load_breast_cancer().feature_names

rfecv = RFECV(
    estimator=RandomForestClassifier(n_estimators=50, random_state=42),
    step=1,
    cv=StratifiedKFold(5),
    scoring='accuracy',
    min_features_to_select=5
)
rfecv.fit(X, y)

print(f"Optimal feature count: {rfecv.n_features_}")
print(f"Selected features:\n  {feature_names[rfecv.support_]}")
```

---

#### 7.3.2 Sequential Feature Selection

**Definition:** A greedy search that adds (forward) or removes (backward) one feature at a time, evaluating each candidate via cross-validation. More computationally intensive than RFE but makes fewer assumptions about the model's internal importance metric.

**Properties of `SequentialFeatureSelector`:**

| Property / Parameter | Description |
|---|---|
| `estimator` | Any scikit-learn estimator |
| `n_features_to_select` | Target number, or `'auto'` |
| `direction` | `'forward'` or `'backward'` |
| `scoring` | CV metric |
| `cv` | Number of folds or splitter |
| `.support_` | Boolean mask of selected features |

```python
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
feature_names = load_iris().feature_names

sfs = SequentialFeatureSelector(
    KNeighborsClassifier(n_neighbors=5),
    n_features_to_select=2,
    direction='forward',
    scoring='accuracy',
    cv=5
)
sfs.fit(X, y)

print("Selected features:", [feature_names[i] for i in sfs.support_.nonzero()[0]])
```

---

### 7.4 Embedded Methods

#### 7.4.1 Tree-Based Feature Importance

**Definition:** Tree ensembles compute a **feature importance score** for each variable as the total impurity reduction (weighted by the number of samples) attributed to splits on that feature, averaged across all trees. Features that appear in more splits, earlier in the tree, and on larger node populations receive higher importance.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
import pandas as pd

X, y = load_breast_cancer(return_X_y=True)
feature_names = load_breast_cancer().feature_names

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X, y)

importance_df = pd.DataFrame({
    'Feature':    feature_names,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

print("Top 10 features:")
print(importance_df.head(10).to_string(index=False))
```

> ⚠️ Tree-based importance has a known bias toward **high-cardinality and continuous features** — they are more likely to be chosen for splits simply because they offer more split points. For unbiased importance, use `permutation_importance`.

---

#### 7.4.2 Permutation Importance

**Definition:** After fitting, each feature is **randomly shuffled** one at a time and the drop in model score is measured. A feature that, when shuffled, causes a large performance drop is clearly important — the model relied on it. A feature that can be scrambled with no effect is irrelevant. This is model-agnostic and unbiased toward cardinality.

**Properties of `permutation_importance`:**

| Property (in result) | Description |
|---|---|
| `.importances_mean` | Mean importance score per feature across repeats |
| `.importances_std` | Standard deviation of importance per feature |
| `.importances` | Full array of shape `(n_features, n_repeats)` |

```python
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
import pandas as pd

X, y = load_breast_cancer(return_X_y=True)
feature_names = load_breast_cancer().feature_names
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

result = permutation_importance(rf, X_test, y_test,
                                n_repeats=10, random_state=42, n_jobs=-1)

perm_df = pd.DataFrame({
    'Feature':   feature_names,
    'Mean Drop': result.importances_mean.round(4),
    'Std':       result.importances_std.round(4)
}).sort_values('Mean Drop', ascending=False)

print(perm_df.head(10).to_string(index=False))
```

---

#### 7.4.3 `SelectFromModel`

**Definition:** A meta-transformer that wraps any model exposing `coef_` or `feature_importances_` and automatically selects features whose importance exceeds a threshold. It can be embedded in a `Pipeline` so that feature selection happens as part of the training workflow.

**Properties of `SelectFromModel`:**

| Property / Parameter | Description |
|---|---|
| `estimator` | Fitted or unfitted model with `coef_` or `feature_importances_` |
| `threshold` | Numeric value, `'mean'`, `'median'`, or `'1.25*mean'` |
| `max_features` | Maximum number of features to select |
| `prefit` | If `True`, assumes estimator is already fitted |
| `.get_support()` | Boolean mask of selected features |
| `.threshold_` | The actual threshold value used |

```python
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)

pipe = Pipeline([
    ('selector', SelectFromModel(
        GradientBoostingClassifier(n_estimators=100, random_state=42),
        threshold='median'
    )),
    ('classifier', GradientBoostingClassifier(n_estimators=100, random_state=42))
])

scores = cross_val_score(pipe, X, y, cv=5, scoring='accuracy')
print(f"CV Accuracy with SelectFromModel: {scores.mean():.4f} ± {scores.std():.4f}")
```

---

### 7.5 Feature Selection Method Comparison

| Method | Family | Model Required | Considers Interactions | Speed |
|---|---|---|---|---|
| Variance Threshold | Filter | ❌ | ❌ | ⚡ Very fast |
| SelectKBest (f_classif) | Filter | ❌ | ❌ | ⚡ Very fast |
| SelectKBest (mutual_info) | Filter | ❌ | ❌ | Fast |
| RFE / RFECV | Wrapper | ✅ | ✅ (implicitly) | Slow |
| Sequential (SFS) | Wrapper | ✅ | ✅ (implicitly) | Slow |
| Tree Importance | Embedded | ✅ | ✅ | Fast |
| Permutation Importance | Embedded | ✅ | ✅ | Moderate |
| SelectFromModel | Embedded | ✅ | ✅ | Fast |

---

## 8. Dimensionality Reduction

### 8.1 Reduction vs. Selection

Feature **selection** retains a subset of original features. Dimensionality **reduction** creates entirely new features — linear or non-linear combinations of the originals — that summarize the data in fewer dimensions. The new features are no longer directly interpretable as the originals.

---

### 8.2 Principal Component Analysis (PCA)

**Definition:** PCA finds the directions of **maximum variance** in the data (called principal components) and projects the data onto those directions. The first component captures the most variance, the second captures the most of what remains, and so on. Components are orthogonal — they are uncorrelated by construction.

PCA is a linear technique and is sensitive to scale, so data should be standardized before applying it.

**Properties of `PCA`:**

| Property / Parameter | Description |
|---|---|
| `n_components` | Number of components to keep; can be int or float (fraction of variance) |
| `whiten` | If `True`, divides components by their standard deviation |
| `.explained_variance_ratio_` | Fraction of variance explained by each component |
| `.explained_variance_` | Absolute variance of each component |
| `.components_` | Principal axes in feature space — shape `(n_components, n_features)` |
| `.singular_values_` | Singular values of the decomposition |

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer
import numpy as np

X, y = load_breast_cancer(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)

# Retain enough components to explain 95% of variance
pca = PCA(n_components=0.95, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"Original features:    {X.shape[1]}")
print(f"Components retained:  {pca.n_components_}")
print(f"Variance explained:   {pca.explained_variance_ratio_.sum():.4f}")
print(f"\nVariance per component: {pca.explained_variance_ratio_.round(3)}")
```

---

### 8.3 t-SNE (t-Distributed Stochastic Neighbor Embedding)

**Definition:** A non-linear dimensionality reduction technique primarily used for **visualization** — reducing high-dimensional data to 2D or 3D for plotting. It models the probability of two points being neighbors in high-dimensional space and attempts to preserve those neighborhood relationships in low-dimensional space. It is not suitable for use as a general preprocessing step before a model.

**Properties of `TSNE`:**

| Property / Parameter | Description |
|---|---|
| `n_components` | Target dimensionality (almost always 2 or 3) |
| `perplexity` | Balances local vs. global structure (typical range: 5–50) |
| `learning_rate` | Step size for optimization (default `'auto'`) |
| `n_iter` | Number of optimization iterations |
| `random_state` | Seed for reproducibility |
| `.embedding_` | The low-dimensional embedding of the training data |
| `.kl_divergence_` | Final KL divergence — lower is better |

```python
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)

tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
X_embedded = tsne.fit_transform(X_scaled)

print(f"Input shape:     {X_scaled.shape}")
print(f"Embedded shape:  {X_embedded.shape}")
print(f"KL Divergence:   {tsne.kl_divergence_:.4f}")
```

---

### 8.4 Truncated SVD (LSA)

**Definition:** Similar to PCA but operates directly on **sparse matrices** without centering the data first. This makes it the method of choice for text data (TF-IDF matrices), where centering would destroy sparsity. It is often called **Latent Semantic Analysis (LSA)** in NLP contexts.

```python
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

corpus = [
    "machine learning is powerful",
    "deep learning uses neural networks",
    "neural networks learn features",
    "machine learning learns from data",
    "data science uses statistics"
]

vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(corpus)    # sparse matrix

svd = TruncatedSVD(n_components=2, random_state=42)
X_reduced = svd.fit_transform(X_tfidf)

print(f"TF-IDF shape:   {X_tfidf.shape}")
print(f"Reduced shape:  {X_reduced.shape}")
print(f"Variance ratio: {svd.explained_variance_ratio_.round(4)}")
```

---

## 9. Feature Engineering for Dates and Text

### 9.1 Datetime Feature Extraction

**Definition:** Raw datetime columns (e.g., `"2023-07-14 15:30:00"`) are not directly usable by models. However, they contain rich cyclical and categorical signals that, once extracted, can be very predictive — hour of day, day of week, month, seasonality, days since an event, and so on.

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({
    'timestamp': pd.date_range('2023-01-01', periods=200, freq='3h')
})

df['hour']          = df['timestamp'].dt.hour
df['day_of_week']   = df['timestamp'].dt.dayofweek       # 0=Monday
df['month']         = df['timestamp'].dt.month
df['is_weekend']    = df['day_of_week'].isin([5, 6]).astype(int)
df['quarter']       = df['timestamp'].dt.quarter
df['days_since_start'] = (df['timestamp'] - df['timestamp'].min()).dt.days

# Cyclical encoding for hour (avoids 23 → 0 discontinuity)
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

print(df[['timestamp', 'hour', 'day_of_week', 'is_weekend',
          'hour_sin', 'hour_cos']].head(8))
```

> **Cyclical encoding** is important for time features. Treating `hour` as a raw integer implies that hour 23 is distant from hour 0, when in reality they are adjacent. Encoding via sine and cosine wraps the feature into a cycle.

---

### 9.2 Text Features — TF-IDF

**Definition:** **Term Frequency–Inverse Document Frequency (TF-IDF)** converts raw text into numerical vectors. TF measures how often a word appears in a document; IDF down-weights words that appear in many documents (common words like "the" carry little discriminative power). The product TF × IDF gives higher weight to words that are frequent in a document but rare across the corpus.

**Properties of `TfidfVectorizer`:**

| Property / Parameter | Description |
|---|---|
| `max_features` | Maximum vocabulary size (keeps top-N by frequency) |
| `ngram_range` | Tuple `(min_n, max_n)` — include unigrams, bigrams, etc. |
| `min_df` | Minimum document frequency to include a term |
| `max_df` | Maximum document frequency — excludes overly common terms |
| `stop_words` | `'english'` to remove common English stop words |
| `sublinear_tf` | If `True`, applies `1 + log(tf)` — dampens high-frequency terms |
| `.vocabulary_` | Dict mapping token to column index |
| `.idf_` | IDF weights for each vocabulary term |
| `get_feature_names_out()` | Array of vocabulary terms in column order |

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import cross_val_score

# Use a small subset of the 20 newsgroups dataset
cats = ['sci.med', 'rec.sport.hockey']
data = fetch_20newsgroups(subset='train', categories=cats, remove=('headers',))

pipe = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                               stop_words='english', sublinear_tf=True)),
    ('clf',   LogisticRegression(max_iter=1000))
])

scores = cross_val_score(pipe, data.data, data.target, cv=5, scoring='accuracy')
print(f"Text Classification CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

# Inspect vocabulary
tfidf = TfidfVectorizer(max_features=20, stop_words='english')
tfidf.fit(data.data)
print("Sample vocabulary:", list(tfidf.vocabulary_.keys())[:10])
```

---

### 9.3 Cyclical Feature Encoding (General)

**Definition:** Any feature that repeats on a cycle — hour (24h), day of week (7 days), month (12 months), compass bearing (360°) — suffers from a **boundary discontinuity** if encoded as a raw integer. The solution is to encode it as a pair of sine and cosine values, mapping the cycle onto a unit circle.

```python
import numpy as np
import pandas as pd

df = pd.DataFrame({'month': range(1, 13)})

df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

print(df)
# January and December now have similar (sin, cos) values
# reflecting their adjacency in the calendar cycle
```
