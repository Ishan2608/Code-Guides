# Decision Trees for Regression
### A Complete By-Hand Walkthrough — Variance Reduction with Continuous and Discrete Features


## What Changes When We Predict Numbers Instead of Classes?

In the classification version of Decision Trees, you split nodes to make groups purer — measured by Entropy or Gini Index. In regression, there are no classes. The target is a continuous number, like a house price, an exam score, or a sensor reading.

**Simple version:** Split the data so that each group has values that are tightly packed around their group average. A group where all cars are priced near \$9k is better than a group where prices range from \$4k to \$19k. The measure of tightness we use is **variance**.

**Technical version:** At each node, select the feature and threshold (or category) that maximally reduces the weighted variance of the target variable across the resulting child nodes. This is called **Variance Reduction**. It replaces Information Gain and Gini Gain entirely. Leaf node predictions are the **mean** of all target values that fall into that leaf.

Everything about handling continuous features — sorting, finding candidate thresholds, evaluating each split — works exactly the same as in the classification tree. Only the scoring formula changes. One important difference from classification: for regression, you must evaluate **every** midpoint between adjacent values as a threshold candidate, not just the ones where the class label changes (because there are no class labels).

---

## The Dataset: Predicting Used Car Selling Price

We predict the selling price (in thousands USD) of a used car. The dataset has a mix of:

- **Age (years)** — continuous
- **Mileage (thousands of miles)** — continuous
- **Fuel Type (Petrol / Diesel)** — discrete, 2 categories
- **Transmission (Manual / Automatic)** — discrete, 2 categories
- **Owners (1 / 2 / 3)** — discrete, ordered multi-category

| Car | Age (yrs) | Mileage (k mi) | Fuel Type | Transmission | Owners | Price ($k) |
|-----|-----------|----------------|-----------|--------------|--------|------------|
| C1  | 2         | 18             | Petrol    | Manual       | 1      | 14.5       |
| C2  | 5         | 52             | Diesel    | Manual       | 2      | 9.8        |
| C3  | 1         | 10             | Petrol    | Automatic    | 1      | 18.2       |
| C4  | 8         | 95             | Diesel    | Manual       | 3      | 5.5        |
| C5  | 3         | 30             | Petrol    | Automatic    | 1      | 15.9       |
| C6  | 6         | 70             | Petrol    | Manual       | 2      | 7.3        |
| C7  | 2         | 20             | Diesel    | Automatic    | 1      | 16.8       |
| C8  | 9         | 110            | Diesel    | Manual       | 3      | 4.2        |
| C9  | 4         | 45             | Petrol    | Manual       | 2      | 10.5       |
| C10 | 7         | 82             | Diesel    | Automatic    | 2      | 8.1        |
| C11 | 1         | 8              | Petrol    | Automatic    | 1      | 19.5       |
| C12 | 5         | 55             | Petrol    | Manual       | 2      | 8.9        |
| C13 | 3         | 28             | Diesel    | Automatic    | 1      | 17.2       |
| C14 | 10        | 120            | Diesel    | Manual       | 3      | 3.8        |

Total: 14 examples.

---

## The Scoring Formula: Variance and Variance Reduction

### Variance of a Node

**Simple version:** Variance is the average squared distance of each value from the group mean. Low variance means values are tightly packed. High variance means they are spread out.

$$
\text{Var}(\text{node}) = \frac{1}{n} \sum_{i=1}^{n} (y_i - \bar{y})^2
$$

where $n$ is the number of examples in the node, $y_i$ is the target value of example $i$, and $\bar{y}$ is the mean of the target values in the node.

### Variance Reduction

For a **binary split** (left and right children):

$$
\text{VR}(f, T) = \text{Var}(\text{parent}) - \left[ \frac{n_L}{n} \cdot \text{Var}(\text{left}) + \frac{n_R}{n} \cdot \text{Var}(\text{right}) \right]
$$

For a **multi-way categorical split** (e.g., Owners with 3 values):

$$
\text{VR}(f) = \text{Var}(\text{parent}) - \sum_{k} \frac{n_k}{n} \cdot \text{Var}(\text{child}_k)
$$

We **maximize** Variance Reduction. The split that reduces variance the most is chosen at each node.

---

## Step 1 — Compute Root Node Variance

All 14 examples are at the root. The prices are:

$$
\{14.5,\ 9.8,\ 18.2,\ 5.5,\ 15.9,\ 7.3,\ 16.8,\ 4.2,\ 10.5,\ 8.1,\ 19.5,\ 8.9,\ 17.2,\ 3.8\}
$$

**Mean:**

$$
\bar{y} = \frac{14.5 + 9.8 + 18.2 + 5.5 + 15.9 + 7.3 + 16.8 + 4.2 + 10.5 + 8.1 + 19.5 + 8.9 + 17.2 + 3.8}{14} = \frac{160.2}{14} = 11.443
$$

**Variance (computing each squared deviation):**

| Car | $y_i$ | $y_i - \bar{y}$ | $(y_i - \bar{y})^2$ |
|-----|--------|-----------------|----------------------|
| C1  | 14.5   | 3.057           | 9.345                |
| C2  | 9.8    | -1.643          | 2.699                |
| C3  | 18.2   | 6.757           | 45.658               |
| C4  | 5.5    | -5.943          | 35.319               |
| C5  | 15.9   | 4.457           | 19.864               |
| C6  | 7.3    | -4.143          | 17.164               |
| C7  | 16.8   | 5.357           | 28.697               |
| C8  | 4.2    | -7.243          | 52.461               |
| C9  | 10.5   | -0.943          | 0.889                |
| C10 | 8.1    | -3.343          | 11.175               |
| C11 | 19.5   | 8.057           | 64.915               |
| C12 | 8.9    | -2.543          | 6.467                |
| C13 | 17.2   | 5.757           | 33.142               |
| C14 | 3.8    | -7.643          | 58.415               |
|     |        | **Sum**         | **386.210**          |

$$
\text{Var}(\text{root}) = \frac{386.210}{14} = \boxed{27.586}
$$

---

## Step 2 — Evaluate Continuous Feature: Age

### Step 2a — Sort by Age with Target Values

| Age  | 1    | 1    | 2    | 2    | 3    | 3    | 4    | 5   | 5   | 6   | 7   | 8   | 9   | 10  |
|------|------|------|------|------|------|------|------|-----|-----|-----|-----|-----|-----|-----|
| Car  | C11  | C3   | C1   | C7   | C5   | C13  | C9   | C2  | C12 | C6  | C10 | C4  | C8  | C14 |
| Price| 19.5 | 18.2 | 14.5 | 16.8 | 15.9 | 17.2 | 10.5 | 9.8 | 8.9 | 7.3 | 8.1 | 5.5 | 4.2 | 3.8 |

### Step 2b — Candidate Thresholds

For regression, we evaluate midpoints between **all** adjacent distinct values (not just where labels change — there are none):

$$
T \in \{1.5,\ 2.5,\ 3.5,\ 4.5,\ 5.5,\ 6.5,\ 7.5,\ 8.5,\ 9.5\}
$$

Each threshold $T$ defines: Left = $\{\text{Age} \leq T\}$, Right = $\{\text{Age} > T\}$.

### Step 2c — Detailed Calculation for T = 3.5

This turns out to be the best split for Age, so we show the full work here.

**Left group** (Age $\leq$ 3.5): C11(19.5), C3(18.2), C1(14.5), C7(16.8), C5(15.9), C13(17.2) — 6 cars

$$
\bar{y}_L = \frac{19.5 + 18.2 + 14.5 + 16.8 + 15.9 + 17.2}{6} = \frac{102.1}{6} = 17.017
$$

$$
\text{Var}(L) = \frac{1}{6}\left[(19.5-17.017)^2 + (18.2-17.017)^2 + (14.5-17.017)^2 + (16.8-17.017)^2 + (15.9-17.017)^2 + (17.2-17.017)^2\right]
$$

$$
= \frac{1}{6}\left[6.165 + 1.400 + 6.336 + 0.047 + 1.248 + 0.033\right] = \frac{15.229}{6} = 2.538
$$

**Right group** (Age $>$ 3.5): C9(10.5), C2(9.8), C12(8.9), C6(7.3), C10(8.1), C4(5.5), C8(4.2), C14(3.8) — 8 cars

$$
\bar{y}_R = \frac{10.5 + 9.8 + 8.9 + 7.3 + 8.1 + 5.5 + 4.2 + 3.8}{8} = \frac{58.1}{8} = 7.263
$$

$$
\text{Var}(R) = \frac{1}{8}\left[(10.5-7.263)^2 + (9.8-7.263)^2 + (8.9-7.263)^2 + (7.3-7.263)^2 + (8.1-7.263)^2 + (5.5-7.263)^2 + (4.2-7.263)^2 + (3.8-7.263)^2\right]
$$

$$
= \frac{1}{8}\left[10.476 + 6.435 + 2.679 + 0.001 + 0.701 + 3.107 + 9.381 + 11.994\right] = \frac{44.774}{8} = 5.597
$$

**Weighted variance and VR:**

$$
\text{Weighted Var} = \frac{6}{14} \cdot 2.538 + \frac{8}{14} \cdot 5.597 = 1.088 + 3.198 = 4.286
$$

$$
\text{VR}(\text{Age},\ T=3.5) = 27.586 - 4.286 = \mathbf{23.300}
$$

### Step 2d — All Age Thresholds: Summary

| Threshold $T$ | Left $n$ | Left Var | Right $n$ | Right Var | Weighted Var | VR |
|---------------|----------|----------|-----------|-----------|--------------|----|
| 1.5 | 2  | 0.422  | 12 | 19.943 | 19.373 | 8.213  |
| 2.5 | 4  | 3.474  | 10 | 15.866 | 12.284 | 15.302 |
| **3.5** | **6**  | **2.538**  | **8**  | **5.597**  | **4.286**  | **23.300** |
| 4.5 | 7  | 8.239  | 7  | 3.697  | 6.119  | 21.467 |
| 5.5 | 8  | 10.491 | 6  | 2.742  | 7.423  | 20.163 |
| 6.5 | 9  | 13.197 | 5  | 2.906  | 9.497  | 18.089 |
| 7.5 | 10 | 15.851 | 4  | 0.486  | 11.466 | 16.120 |
| 8.5 | 11 | 18.534 | 3  | 0.089  | 14.565 | 13.021 |
| 9.5 | 12 | 20.749 | 2  | 0.040  | 17.793 | 9.793  |

Best Age split: $T = 3.5$ with $\text{VR} = 23.300$

---

## Step 3 — Evaluate Continuous Feature: Mileage

### Sorted Mileage with Target Values

| Mileage | 8    | 10   | 18   | 20   | 28   | 30   | 45   | 52  | 55  | 70  | 82  | 95  | 110 | 120 |
|---------|------|------|------|------|------|------|------|-----|-----|-----|-----|-----|-----|-----|
| Car     | C11  | C3   | C1   | C7   | C13  | C5   | C9   | C2  | C12 | C6  | C10 | C4  | C8  | C14 |
| Price   | 19.5 | 18.2 | 14.5 | 16.8 | 17.2 | 15.9 | 10.5 | 9.8 | 8.9 | 7.3 | 8.1 | 5.5 | 4.2 | 3.8 |

Candidate thresholds: $T \in \{9, 14, 19, 24, 29, 37.5, 48.5, 53.5, 62.5, 76, 88.5, 102.5, 115\}$

### Detailed Calculation for T = 29

**Left** (Mileage $\leq$ 29): C11(19.5), C3(18.2), C1(14.5), C7(16.8), C13(17.2), C5(15.9) — 6 cars

$$
\bar{y}_L = 17.017, \quad \text{Var}(L) = 2.538 \quad \text{(identical group to Age } T=3.5\text{)}
$$

**Right** (Mileage $>$ 29): C9(10.5), C2(9.8), C12(8.9), C6(7.3), C10(8.1), C4(5.5), C8(4.2), C14(3.8) — 8 cars

$$
\bar{y}_R = 7.263, \quad \text{Var}(R) = 5.597
$$

$$
\text{VR}(\text{Mileage},\ T=29) = 27.586 - \left[\frac{6}{14}(2.538) + \frac{8}{14}(5.597)\right] = 27.586 - 4.286 = \mathbf{23.300}
$$

This is the same VR as Age at $T = 3.5$, because Mileage and Age are strongly correlated in this dataset — they produce identical groupings. This is common with correlated features on small datasets.

### All Mileage Thresholds: Summary

| Threshold $T$ | Left $n$ | Left Var | Right $n$ | Right Var | Weighted Var | VR |
|---------------|----------|----------|-----------|-----------|--------------|----|
| 9     | 2  | 0.422  | 12 | 19.943 | 19.373 | 8.213  |
| 14    | 3  | 3.406  | 11 | 18.534 | 15.845 | 11.741 |
| 19    | 4  | 3.474  | 10 | 15.866 | 12.284 | 15.302 |
| 24    | 5  | 1.866  | 9  | 15.432 | 11.600 | 15.986 |
| **29**    | **6**  | **2.538**  | **8**  | **5.597**  | **4.286**  | **23.300** |
| 37.5  | 7  | 8.239  | 7  | 3.697  | 6.119  | 21.467 |
| 48.5  | 8  | 15.300 | 6  | 2.742  | 10.000 | 17.586 |
| 53.5  | 9  | 13.197 | 5  | 2.906  | 9.497  | 18.089 |
| 62.5  | 10 | 15.851 | 4  | 0.486  | 11.466 | 16.120 |
| 76    | 11 | 18.534 | 3  | 0.089  | 14.565 | 13.021 |
| 88.5  | 12 | 20.749 | 2  | 0.040  | 17.793 | 9.793  |
| 102.5 | 13 | 22.941 | 1  | 0.000  | 21.302 | 6.284  |
| 115   | 13 | 22.941 | 1  | 0.000  | 21.302 | 6.284  |

Best Mileage split: $T = 29$ with $\text{VR} = 23.300$

---

## Step 4 — Evaluate Discrete Feature: Fuel Type

Fuel Type is binary (Petrol / Diesel). There is exactly one possible split — no threshold search needed.

**Petrol:** C1(14.5), C3(18.2), C5(15.9), C6(7.3), C9(10.5), C11(19.5), C12(8.9) — 7 cars

$$
\bar{y}_{\text{Petrol}} = \frac{94.8}{7} = 13.543
$$

$$
\text{Var}(\text{Petrol}) = \frac{1}{7}\left[(14.5-13.543)^2 + (18.2-13.543)^2 + (15.9-13.543)^2 + (7.3-13.543)^2 + (10.5-13.543)^2 + (19.5-13.543)^2 + (8.9-13.543)^2\right]
$$

$$
= \frac{1}{7}\left[0.916 + 21.688 + 5.554 + 38.968 + 9.261 + 35.481 + 21.567\right] = \frac{133.435}{7} = 19.062
$$

**Diesel:** C2(9.8), C4(5.5), C7(16.8), C8(4.2), C10(8.1), C13(17.2), C14(3.8) — 7 cars

$$
\bar{y}_{\text{Diesel}} = \frac{65.4}{7} = 9.343
$$

$$
\text{Var}(\text{Diesel}) = \frac{1}{7}\left[(9.8-9.343)^2 + (5.5-9.343)^2 + (16.8-9.343)^2 + (4.2-9.343)^2 + (8.1-9.343)^2 + (17.2-9.343)^2 + (3.8-9.343)^2\right]
$$

$$
= \frac{1}{7}\left[0.209 + 14.768 + 55.601 + 26.469 + 1.546 + 61.713 + 30.721\right] = \frac{191.027}{7} = 27.290
$$

$$
\text{VR}(\text{Fuel Type}) = 27.586 - \left[\frac{7}{14}(19.062) + \frac{7}{14}(27.290)\right] = 27.586 - 23.176 = \mathbf{4.410}
$$

---

## Step 5 — Evaluate Discrete Feature: Transmission

**Manual:** C1(14.5), C2(9.8), C4(5.5), C6(7.3), C8(4.2), C9(10.5), C12(8.9), C14(3.8) — 8 cars

$$
\bar{y}_{\text{Man}} = \frac{64.5}{8} = 8.063
$$

$$
\text{Var}(\text{Man}) = \frac{1}{8}\left[(14.5-8.063)^2 + (9.8-8.063)^2 + (5.5-8.063)^2 + (7.3-8.063)^2 + (4.2-8.063)^2 + (10.5-8.063)^2 + (8.9-8.063)^2 + (3.8-8.063)^2\right]
$$

$$
= \frac{1}{8}\left[41.434 + 3.017 + 6.566 + 0.582 + 14.924 + 5.938 + 0.701 + 18.173\right] = \frac{91.335}{8} = 11.417
$$

**Automatic:** C3(18.2), C5(15.9), C7(16.8), C10(8.1), C11(19.5), C13(17.2) — 6 cars

$$
\bar{y}_{\text{Auto}} = \frac{95.7}{6} = 15.950
$$

$$
\text{Var}(\text{Auto}) = \frac{1}{6}\left[(18.2-15.95)^2 + (15.9-15.95)^2 + (16.8-15.95)^2 + (8.1-15.95)^2 + (19.5-15.95)^2 + (17.2-15.95)^2\right]
$$

$$
= \frac{1}{6}\left[5.063 + 0.003 + 0.723 + 61.503 + 12.603 + 1.563\right] = \frac{81.458}{6} = 13.576
$$

$$
\text{VR}(\text{Transmission}) = 27.586 - \left[\frac{8}{14}(11.417) + \frac{6}{14}(13.576)\right] = 27.586 - \left[6.524 + 5.819\right] = 27.586 - 12.343 = \mathbf{15.243}
$$

---

## Step 6 — Evaluate Discrete Feature: Owners (3-way split)

Owners has three categories: 1, 2, 3. We perform a 3-way split and compute the weighted variance across all three child groups.

**Owners = 1:** C1(14.5), C3(18.2), C5(15.9), C7(16.8), C11(19.5), C13(17.2) — 6 cars

$$
\bar{y}_1 = \frac{102.1}{6} = 17.017
$$

$$
\text{Var}(1) = \frac{1}{6}\left[(14.5-17.017)^2 + (18.2-17.017)^2 + (15.9-17.017)^2 + (16.8-17.017)^2 + (19.5-17.017)^2 + (17.2-17.017)^2\right]
$$

$$
= \frac{1}{6}\left[6.334 + 1.400 + 1.248 + 0.047 + 6.166 + 0.033\right] = \frac{15.228}{6} = 2.538
$$

**Owners = 2:** C2(9.8), C6(7.3), C9(10.5), C10(8.1), C12(8.9) — 5 cars

$$
\bar{y}_2 = \frac{44.6}{5} = 8.920
$$

$$
\text{Var}(2) = \frac{1}{5}\left[(9.8-8.92)^2 + (7.3-8.92)^2 + (10.5-8.92)^2 + (8.1-8.92)^2 + (8.9-8.92)^2\right]
$$

$$
= \frac{1}{5}\left[0.774 + 2.624 + 2.496 + 0.672 + 0.000\right] = \frac{6.566}{5} = 1.313
$$

**Owners = 3:** C4(5.5), C8(4.2), C14(3.8) — 3 cars

$$
\bar{y}_3 = \frac{13.5}{3} = 4.500
$$

$$
\text{Var}(3) = \frac{1}{3}\left[(5.5-4.5)^2 + (4.2-4.5)^2 + (3.8-4.5)^2\right] = \frac{1}{3}\left[1.000 + 0.090 + 0.490\right] = \frac{1.580}{3} = 0.527
$$

**Weighted variance and VR:**

$$
\text{Weighted Var} = \frac{6}{14}(2.538) + \frac{5}{14}(1.313) + \frac{3}{14}(0.527) = 1.088 + 0.469 + 0.113 = 1.670
$$

$$
\text{VR}(\text{Owners}) = 27.586 - 1.670 = \mathbf{25.916}
$$

---

## Step 7 — Compare All Features at the Root

| Feature                        | Best Split                  | Variance Reduction |
|-------------------------------|-----------------------------|--------------------|
| Age (continuous)               | $T = 3.5$ (Age $\leq$ 3.5) | 23.300             |
| Mileage (continuous)           | $T = 29$ (Mileage $\leq$ 29) | 23.300           |
| Fuel Type (discrete)           | Petrol vs Diesel            | 4.410              |
| Transmission (discrete)        | Manual vs Automatic         | 15.243             |
| **Owners (discrete, 3-way)**   | **3-way: 1 / 2 / 3**       | **25.916**         |

**Winner: Owners with $\text{VR} = 25.916$**

Owners produces the cleanest groups: first-owner cars cluster near $17k, two-owner near $8.9k, and three-owner near $4.5k. This makes strong intuitive sense for a used car market.

The root node splits on **Owners**.

---

## Step 8 — Growing the Tree: Child Node Splits

### Child Node A: Owners = 1 (6 cars)

Cars: C1(14.5), C3(18.2), C5(15.9), C7(16.8), C11(19.5), C13(17.2)

$$
\bar{y}_A = 17.017, \quad \text{Var}(A) = 2.538
$$

We evaluate all features on this 6-example subset to decide whether to split further.

**Age on Owners=1 subset (sorted):**

| Age  | 1    | 1    | 2    | 2    | 3    | 3    |
|------|------|------|------|------|------|------|
| Car  | C11  | C3   | C1   | C7   | C5   | C13  |
| Price| 19.5 | 18.2 | 14.5 | 16.8 | 15.9 | 17.2 |

Best threshold $T = 1.5$:

$$
\text{Left (Age} \leq 1.5\text{): } \{C11(19.5),\ C3(18.2)\},\quad \bar{y} = 18.850,\quad \text{Var} = 0.423
$$

$$
\text{Right (Age} > 1.5\text{): } \{C1(14.5),\ C7(16.8),\ C5(15.9),\ C13(17.2)\},\quad \bar{y} = 16.100,\quad \text{Var} = 0.808
$$

$$
\text{VR}(\text{Age},\ T=1.5) = 2.538 - \left[\frac{2}{6}(0.423) + \frac{4}{6}(0.808)\right] = 2.538 - [0.141 + 0.539] = 2.538 - 0.680 = \mathbf{1.858}
$$

**Transmission on Owners=1 subset:**

Manual: only C1(14.5) — 1 car, $\text{Var} = 0$

Automatic: C3(18.2), C5(15.9), C7(16.8), C11(19.5), C13(17.2) — 5 cars

$$
\bar{y}_{\text{Auto}} = \frac{87.6}{5} = 17.520, \quad \text{Var} = \frac{1}{5}\left[0.518 + 2.601 + 0.518 + 3.840 + 0.102\right] = \frac{7.579}{5} = 1.516
$$

$$
\text{VR}(\text{Transmission}) = 2.538 - \left[\frac{1}{6}(0) + \frac{5}{6}(1.516)\right] = 2.538 - 1.263 = \mathbf{1.275}
$$

**Summary for Owners=1 node:**

| Feature        | Best Split    | VR    |
|----------------|---------------|-------|
| **Age**        | $T = 1.5$     | **1.858** |
| Mileage        | $T = 14$      | 1.858 |
| Transmission   | Man vs Auto   | 1.275 |
| Fuel Type      | Petrol/Diesel | 0.312 |

Best split: **Age $\leq$ 1.5** (tied with Mileage $\leq$ 14 — same groups due to correlation; we use Age).

**Result of Owners=1 split:**

| Sub-node          | Cars                 | Prices                  | Leaf Prediction |
|-------------------|----------------------|-------------------------|-----------------|
| A1: Age $\leq$ 1.5 | C11, C3             | 19.5, 18.2              | $\bar{y} = 18.850$ |
| A2: Age $>$ 1.5   | C1, C7, C5, C13     | 14.5, 16.8, 15.9, 17.2 | $\bar{y} = 16.100$ |

Both A1 and A2 are declared **leaf nodes** — further splitting would leave groups too small to generalise.

### Child Node B: Owners = 2 (5 cars)

Cars: C2(9.8), C6(7.3), C9(10.5), C10(8.1), C12(8.9)

$$
\bar{y}_B = 8.920, \quad \text{Var}(B) = 1.313
$$

The variance is already very low relative to the root (1.313 vs 27.586). A quick check of the best available split (Transmission):

$$
\text{Manual: } \{C2(9.8),\ C6(7.3),\ C9(10.5),\ C12(8.9)\},\quad \bar{y} = 9.125,\quad \text{Var} = 1.374
$$

$$
\text{Automatic: } \{C10(8.1)\},\quad \text{Var} = 0
$$

$$
\text{VR}(\text{Transmission}) = 1.313 - \left[\frac{4}{5}(1.374) + \frac{1}{5}(0)\right] = 1.313 - 1.099 = 0.214
$$

Diminishing returns — all features give $\text{VR} < 0.8$ on this node. We declare Owners=2 a **leaf node**.

$$
\text{Leaf Prediction: } \bar{y} = 8.920
$$

### Child Node C: Owners = 3 (3 cars)

Cars: C4(5.5), C8(4.2), C14(3.8)

$$
\bar{y}_C = 4.500, \quad \text{Var}(C) = 0.527
$$

Only 3 examples remain — splitting further would create children of 1-2 examples, which is unhelpful for generalisation.

$$
\text{Leaf Prediction: } \bar{y} = 4.500
$$

---

## Step 9 — The Final Regression Tree

```
                        [Owners?]
               __________|__________
              /           |          \
         Owners=1      Owners=2    Owners=3
       [Age <= 1.5?]    LEAF          LEAF
        /        \     Pred=8.92    Pred=4.50
      Yes          No
     LEAF         LEAF
   Pred=18.85   Pred=16.10
```

### Training Predictions and Errors

| Car | Owners | Age | Actual ($k) | Predicted ($k) | Error |
|-----|--------|-----|-------------|----------------|-------|
| C11 | 1      | 1   | 19.5        | 18.85          | -0.65 |
| C3  | 1      | 1   | 18.2        | 18.85          | +0.65 |
| C1  | 1      | 2   | 14.5        | 16.10          | +1.60 |
| C7  | 1      | 2   | 16.8        | 16.10          | -0.70 |
| C5  | 1      | 3   | 15.9        | 16.10          | +0.20 |
| C13 | 1      | 3   | 17.2        | 16.10          | -1.10 |
| C2  | 2      | 5   | 9.8         | 8.92           | -0.88 |
| C6  | 2      | 6   | 7.3         | 8.92           | +1.62 |
| C9  | 2      | 4   | 10.5        | 8.92           | -1.58 |
| C10 | 2      | 7   | 8.1         | 8.92           | +0.82 |
| C12 | 2      | 5   | 8.9         | 8.92           | +0.02 |
| C4  | 3      | 8   | 5.5         | 4.50           | -1.00 |
| C8  | 3      | 9   | 4.2         | 4.50           | +0.30 |
| C14 | 3      | 10  | 3.8         | 4.50           | +0.70 |

**Mean Squared Error (MSE):**

$$
\text{MSE} = \frac{1}{14}\sum_{i=1}^{14}(y_i - \hat{y}_i)^2
$$

$$
= \frac{1}{14}\left[0.423 + 0.423 + 2.560 + 0.490 + 0.040 + 1.210 + 0.774 + 2.624 + 2.498 + 0.672 + 0.000 + 1.000 + 0.090 + 0.490\right]
$$

$$
= \frac{12.794}{14} = \mathbf{0.914}
$$

$$
\text{RMSE} = \sqrt{0.914} = \mathbf{0.956}
$$

The tree reduced variance from $27.586$ at the root down to an MSE of $0.914$ on training data — roughly a 97% reduction.

---

## Step 10 — Making Predictions on New Examples

To predict the price of a new car, walk it down the tree by answering the split condition at each node.

**New car 1:** Age=4, Mileage=40, Fuel=Petrol, Transmission=Automatic, Owners=2

- Node 1 (Root): Owners = 2 $\rightarrow$ go to Owners=2 leaf.
- **Prediction: \$8.92k**

**New car 2:** Age=1, Mileage=12, Fuel=Petrol, Transmission=Automatic, Owners=1

- Node 1 (Root): Owners = 1 $\rightarrow$ go to Owners=1 subtree.
- Node 2: Age $\leq$ 1.5? Age=1, so Yes $\rightarrow$ go to leaf A1.
- **Prediction: \$18.85k**

**New car 3:** Age=7, Mileage=85, Fuel=Diesel, Transmission=Manual, Owners=3

- Node 1 (Root): Owners = 3 $\rightarrow$ go to Owners=3 leaf.
- **Prediction: \$4.50k**

---

## Stopping Criteria in Regression Trees

A regression tree will keep splitting until every leaf has exactly one example (zero variance) if you let it. That is severe overfitting. Stopping criteria prevent this.

| Criterion | What it does | Typical setting |
|-----------|--------------|-----------------|
| `min_samples_split` | Do not split a node with fewer than $N$ examples | $N = 5$ or $10$ |
| `min_samples_leaf` | Do not create a leaf with fewer than $N$ examples | $N = 2$ or $5$ |
| `max_depth` | Stop after the tree reaches depth $D$ | $D = 3$ or $5$ |
| `min_variance_reduction` | Only split if $\text{VR} > \epsilon$ | $\epsilon = 0.01 \times \text{Var}(\text{root})$ |
| `max_leaf_nodes` | Cap the total number of leaf nodes | $10$ or $20$ |

In the walkthrough above, Owners=2 and Owners=3 were declared leaves using implicit judgment about diminishing returns. In code, `min_samples_split=4` would have achieved the same outcome automatically.

---

## Key Differences: Regression Trees vs. Classification Trees

| Aspect | Classification Tree | Regression Tree |
|--------|---------------------|-----------------|
| Target variable | Discrete class labels | Continuous numeric values |
| Impurity measure | Entropy or Gini Index | Variance |
| Gain measure | Information Gain or Gini Gain | Variance Reduction |
| Leaf prediction | Majority class | Mean of target values |
| Threshold candidates | Between **label-change** boundaries | Between **all** adjacent distinct values |
| Pure node | All same class: $\text{Entropy}=0$, $\text{Gini}=0$ | All same value: $\text{Var}=0$ |
| Error metric | Accuracy, F1, Log Loss | MSE, RMSE, MAE |

---

## Summary: The Complete Algorithm

Given a node with $n$ examples and a continuous target column:

**1.** Compute $\text{Var}(\text{node}) = \dfrac{1}{n}\displaystyle\sum_{i=1}^{n}(y_i - \bar{y})^2$

**2.** For each feature:
- If **continuous**: sort values, generate all midpoint thresholds $T_j = \dfrac{v_j + v_{j+1}}{2}$, compute $\text{VR}$ for each, record the best.
- If **discrete (2 categories)**: one direct split, compute $\text{VR}$ once.
- If **discrete ($K > 2$ categories)**: $K$-way split, compute $\text{VR} = \text{Var}(\text{parent}) - \displaystyle\sum_k \dfrac{n_k}{n}\text{Var}(\text{child}_k)$.

**3.** Select the feature (and threshold if continuous) with the highest $\text{VR}$.

**4.** Split the node. Recurse on each child.

**5.** Stop if any stopping criterion is met. That node becomes a **leaf**.

**6.** Leaf prediction = $\bar{y}$ of all examples that reached that leaf.

The threshold-finding step for continuous features is identical to the classification case — only the scoring formula changes from entropy or Gini to variance.
