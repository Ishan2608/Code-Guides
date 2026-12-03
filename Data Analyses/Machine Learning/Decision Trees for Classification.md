# Decision Trees with Continuous Features: A Complete By-Hand Guide

## What You Already Know vs. What This Teaches

You already know how to split on categorical features like `Outlook = Sunny | Overcast | Rain`. The question this document answers is: **what do you do when a feature is a number**, like `Temperature = 85`, `Humidity = 90`, or `Wind Speed = 12.3`?

The core challenge: a continuous feature has infinite possible values. You cannot enumerate splits the way you do with categories. You need a principled way to find **one threshold** that best divides the data.

The good news: the math (Entropy, Information Gain, Gini Index, Gini Gain) stays exactly the same. Only the **threshold-finding step** is new.

---

## The Dataset

We use a modified Play Tennis dataset where Temperature and Humidity are now **continuous** (actual numbers), while Outlook and Wind remain categorical.

| Day | Outlook  | Temperature (F) | Humidity (%) | Wind   | Play? |
|-----|----------|-----------------|--------------|--------|-------|
| D1  | Sunny    | 85              | 85           | Weak   | No    |
| D2  | Sunny    | 80              | 90           | Strong | No    |
| D3  | Overcast | 83              | 78           | Weak   | Yes   |
| D4  | Rain     | 70              | 96           | Weak   | Yes   |
| D5  | Rain     | 68              | 80           | Weak   | Yes   |
| D6  | Rain     | 65              | 70           | Strong | No    |
| D7  | Overcast | 64              | 65           | Strong | Yes   |
| D8  | Sunny    | 72              | 95           | Weak   | No    |
| D9  | Sunny    | 69              | 70           | Weak   | Yes   |
| D10 | Rain     | 75              | 80           | Weak   | Yes   |
| D11 | Sunny    | 75              | 70           | Strong | Yes   |
| D12 | Overcast | 72              | 90           | Strong | Yes   |
| D13 | Overcast | 81              | 75           | Weak   | Yes   |
| D14 | Rain     | 71              | 91           | Strong | No    |

Total: 14 examples. Play=Yes: 9, Play=No: 5.

---

## The Key Idea: How to Handle a Continuous Feature

**Simple version:** Sort the feature values. Try splitting between every adjacent pair. Pick the split that gives the best score.

**Technical version:** For a continuous feature with n distinct values, there are at most n-1 candidate thresholds. Each threshold T defines a binary split: left group where feature <= T, right group where feature > T. You evaluate every candidate threshold using your chosen criterion (Information Gain or Gini Gain) and select the one with the highest score.

**The candidate threshold formula:**
For each pair of adjacent sorted values v_i and v_{i+1}:

```
threshold = (v_i + v_{i+1}) / 2
```

You only need to consider thresholds between values where the **class label changes**. This is an optimization you can apply by hand to save work.

---

## Part 1: Entropy and Information Gain Method

### Step 1.1 — Compute Root Entropy

The root has 9 Yes and 5 No examples out of 14.

```
P(Yes) = 9/14
P(No)  = 5/14

Entropy(root) = -P(Yes) * log2(P(Yes)) - P(No) * log2(P(No))
              = -(9/14) * log2(9/14) - (5/14) * log2(5/14)
              = -(0.6429) * (-0.6375) - (0.3571) * (-1.4854)
              = 0.4097 + 0.5305
              = 0.9402
```

Root Entropy = **0.9402 bits**

---

### Step 1.2 — Information Gain for Categorical Feature: Outlook

This is what you already know. Let us compute it to have a baseline for comparison.

Split by Outlook:
- Sunny: D1, D2, D8, D9, D11 → Yes=2, No=3
- Overcast: D3, D7, D12, D13 → Yes=4, No=0
- Rain: D4, D5, D6, D10, D14 → Yes=3, No=2

```
Entropy(Sunny)    = -(2/5)*log2(2/5) - (3/5)*log2(3/5)
                  = -(0.4)*(-1.3219) - (0.6)*(-0.7370)
                  = 0.5288 + 0.4422 = 0.9710

Entropy(Overcast) = -(4/4)*log2(4/4) - 0
                  = 0  (pure node)

Entropy(Rain)     = -(3/5)*log2(3/5) - (2/5)*log2(2/5)
                  = 0.9710  (symmetric to Sunny)

Weighted Entropy  = (5/14)*0.9710 + (4/14)*0 + (5/14)*0.9710
                  = 0.3468 + 0 + 0.3468
                  = 0.6935

IG(Outlook) = 0.9402 - 0.6935 = 0.2467
```

IG(Outlook) = **0.2467 bits**

---

### Step 1.3 — Information Gain for Continuous Feature: Temperature

**Step 1.3a — Sort Temperature values with their labels**

| Temperature | Label |
|-------------|-------|
| 64          | Yes   |
| 65          | No    |
| 68          | Yes   |
| 69          | Yes   |
| 70          | Yes   |
| 71          | No    |
| 72          | No    |
| 72          | Yes   |
| 75          | Yes   |
| 75          | Yes   |
| 80          | No    |
| 81          | Yes   |
| 83          | Yes   |
| 85          | No    |

**Step 1.3b — Identify candidate thresholds**

Adjacent pairs where the class label changes (to minimize work):

| Between values | Label changes? | Threshold |
|----------------|----------------|-----------|
| 64 → 65        | Yes→No         | 64.5      |
| 65 → 68        | No→Yes         | 66.5      |
| 68 → 69        | Yes→Yes        | — (skip)  |
| 69 → 70        | Yes→Yes        | — (skip)  |
| 70 → 71        | Yes→No         | 70.5      |
| 71 → 72        | No→No, No→Yes  | 71.5      |
| 72 → 75        | Yes→Yes        | — (skip)  |
| 75 → 80        | Yes→No         | 77.5      |
| 80 → 81        | No→Yes         | 80.5      |
| 81 → 83        | Yes→Yes        | — (skip)  |
| 83 → 85        | Yes→No         | 84        |

Candidate thresholds: **64.5, 66.5, 70.5, 71.5, 77.5, 80.5, 84**

**Step 1.3c — Evaluate each threshold**

For each threshold T, split into Left (Temp <= T) and Right (Temp > T), compute weighted entropy, then IG.

**Threshold T = 64.5**
- Left (<=64.5): D7 (64, Yes) → 1 Yes, 0 No
- Right (>64.5): 8 Yes, 5 No

```
Entropy(Left)  = 0  (pure)
Entropy(Right) = -(8/13)*log2(8/13) - (5/13)*log2(5/13)
               = -(0.6154)*(-0.7004) - (0.3846)*(-1.3785)
               = 0.4310 + 0.5302 = 0.9612

Weighted = (1/14)*0 + (13/14)*0.9612 = 0.8924
IG = 0.9402 - 0.8924 = 0.0478
```

**Threshold T = 66.5**
- Left (<=66.5): D7(64,Y), D6(65,N) → 1 Yes, 1 No
- Right (>66.5): 8 Yes, 4 No

```
Entropy(Left)  = -(1/2)*log2(1/2) - (1/2)*log2(1/2)
               = 1.0

Entropy(Right) = -(8/12)*log2(8/12) - (4/12)*log2(4/12)
               = -(0.6667)*(-0.5850) - (0.3333)*(-1.5850)
               = 0.3900 + 0.5283 = 0.9183

Weighted = (2/14)*1.0 + (12/14)*0.9183 = 0.1429 + 0.7871 = 0.9300
IG = 0.9402 - 0.9300 = 0.0102
```

**Threshold T = 70.5**
- Left (<=70.5): D7(64,Y), D6(65,N), D5(68,Y), D9(69,Y), D4(70,Y) → 4 Yes, 1 No
- Right (>70.5): 5 Yes, 4 No

```
Entropy(Left)  = -(4/5)*log2(4/5) - (1/5)*log2(1/5)
               = -(0.8)*(-0.3219) - (0.2)*(-2.3219)
               = 0.2575 + 0.4644 = 0.7219

Entropy(Right) = -(5/9)*log2(5/9) - (4/9)*log2(4/9)
               = -(0.5556)*(-0.8480) - (0.4444)*(-1.1699)
               = 0.4711 + 0.5200 = 0.9911

Weighted = (5/14)*0.7219 + (9/14)*0.9911 = 0.2578 + 0.6371 = 0.8950
IG = 0.9402 - 0.8950 = 0.0452
```

**Threshold T = 71.5**
- Left (<=71.5): D7(64,Y), D6(65,N), D5(68,Y), D9(69,Y), D4(70,Y), D14(71,N) → 4Y, 2N
- Right (>71.5): 5Y, 3N

```
Entropy(Left)  = -(4/6)*log2(4/6) - (2/6)*log2(2/6)
               = -(0.6667)*(-0.5850) - (0.3333)*(-1.5850)
               = 0.3900 + 0.5283 = 0.9183

Entropy(Right) = -(5/8)*log2(5/8) - (3/8)*log2(3/8)
               = -(0.625)*(-0.6781) - (0.375)*(-1.4150)
               = 0.4238 + 0.5306 = 0.9544

Weighted = (6/14)*0.9183 + (8/14)*0.9544 = 0.3935 + 0.5454 = 0.9389
IG = 0.9402 - 0.9389 = 0.0013
```

**Threshold T = 77.5**
- Left (<=77.5): D7(64,Y),D6(65,N),D5(68,Y),D9(69,Y),D4(70,Y),D14(71,N),D8(72,N),D12(72,Y),D10(75,Y),D11(75,Y) → 7Y, 3N
- Right (>77.5): D2(80,N),D13(81,Y),D3(83,Y),D1(85,N) → 2Y, 2N

```
Entropy(Left)  = -(7/10)*log2(7/10) - (3/10)*log2(3/10)
               = -(0.7)*(-0.5146) - (0.3)*(-1.7370)
               = 0.3602 + 0.5211 = 0.8813

Entropy(Right) = -(2/4)*log2(2/4) - (2/4)*log2(2/4)
               = 1.0

Weighted = (10/14)*0.8813 + (4/14)*1.0 = 0.6295 + 0.2857 = 0.9152
IG = 0.9402 - 0.9152 = 0.0250
```

**Threshold T = 80.5**
- Left (<=80.5): 7Y, 4N
- Right (>80.5): D13(81,Y), D3(83,Y), D1(85,N) → 2Y, 1N

```
Entropy(Left)  = -(7/11)*log2(7/11) - (4/11)*log2(4/11)
               = -(0.6364)*(-0.6520) - (0.3636)*(-1.4594)
               = 0.4149 + 0.5307 = 0.9456

Entropy(Right) = -(2/3)*log2(2/3) - (1/3)*log2(1/3)
               = -(0.6667)*(-0.5850) - (0.3333)*(-1.5850)
               = 0.3900 + 0.5283 = 0.9183

Weighted = (11/14)*0.9456 + (3/14)*0.9183 = 0.7429 + 0.1968 = 0.9397
IG = 0.9402 - 0.9397 = 0.0005
```

**Threshold T = 84**
- Left (<=84): D7(64,Y),D6(65,N),D5(68,Y),D9(69,Y),D4(70,Y),D14(71,N),D8(72,N),D12(72,Y),D10(75,Y),D11(75,Y),D2(80,N),D13(81,Y),D3(83,Y) → 9Y, 4N
- Right (>84): D1(85,N) → 0Y, 1N

```
Entropy(Left)  = -(9/13)*log2(9/13) - (4/13)*log2(4/13)
               = -(0.6923)*(-0.5306) - (0.3077)*(-1.7004)
               = 0.3673 + 0.5232 = 0.8905

Entropy(Right) = 0  (pure)

Weighted = (13/14)*0.8905 + (1/14)*0 = 0.8270
IG = 0.9402 - 0.8270 = 0.0702  (but this is misleading — right group has only 1 sample)
```

**Step 1.3d — Summary of Temperature thresholds**

| Threshold | IG     |
|-----------|--------|
| 64.5      | 0.0478 |
| 66.5      | 0.0102 |
| 70.5      | 0.0452 |
| 71.5      | 0.0013 |
| 77.5      | 0.0250 |
| 80.5      | 0.0005 |
| 84.0      | 0.0702 |

Best threshold for Temperature: **T = 84** with IG = 0.0702 (but right child has just 1 sample — in practice, many implementations add a minimum samples constraint; we note this and still proceed for learning purposes).

The second-best practically useful split: **T = 64.5** with IG = 0.0478.

Best IG(Temperature) using T=84: **0.0702**

---

### Step 1.4 — Information Gain for Continuous Feature: Humidity

**Step 1.4a — Sort Humidity values with labels**

| Humidity | Label |
|----------|-------|
| 65       | Yes   |
| 70       | Yes   |
| 70       | Yes   |
| 70       | No    |
| 75       | Yes   |
| 78       | Yes   |
| 80       | Yes   |
| 80       | Yes   |
| 80       | No    |
| 85       | No    |
| 90       | No    |
| 90       | Yes   |
| 91       | No    |
| 95       | No    |
| 96       | Yes   |

Wait — that is 15 rows but we only have 14 days. Let us recount from the dataset table:

D1=85(N), D2=90(N), D3=78(Y), D4=96(Y), D5=80(Y), D6=70(N), D7=65(Y), D8=95(N), D9=70(Y), D10=80(Y), D11=70(Y), D12=90(Y), D13=75(Y), D14=91(N).

| Humidity | Label |
|----------|-------|
| 65       | Yes   |
| 70       | No    |
| 70       | Yes   |
| 70       | Yes   |
| 75       | Yes   |
| 78       | Yes   |
| 80       | Yes   |
| 80       | Yes   |
| 85       | No    |
| 90       | No    |
| 90       | Yes   |
| 91       | No    |
| 95       | No    |
| 96       | Yes   |

**Step 1.4b — Candidate thresholds (where label changes)**

| Between   | Change?  | Threshold |
|-----------|----------|-----------|
| 65→70     | Y→N      | 67.5      |
| 70→75     | mixed→Y  | 72.5      |
| 75→78     | Y→Y      | skip      |
| 78→80     | Y→Y      | skip      |
| 80→85     | Y→N      | 82.5      |
| 85→90     | N→mixed  | 87.5      |
| 90→91     | Y→N      | 90.5      |
| 91→95     | N→N      | skip      |
| 95→96     | N→Y      | 95.5      |

Candidate thresholds: **67.5, 72.5, 82.5, 87.5, 90.5, 95.5**

**Step 1.4c — Evaluate each threshold**

**Threshold T = 67.5**
- Left (<=67.5): D7(65,Y) → 1Y, 0N
- Right (>67.5): 8Y, 5N

```
Entropy(Left)  = 0
Entropy(Right) = same as before: 0.9612
Weighted = (1/14)*0 + (13/14)*0.9612 = 0.8924
IG = 0.9402 - 0.8924 = 0.0478
```

**Threshold T = 72.5**
- Left (<=72.5): D7(65,Y), D6(70,N), D9(70,Y), D11(70,Y) → 3Y, 1N
- Right (>72.5): 6Y, 4N

```
Entropy(Left)  = -(3/4)*log2(3/4) - (1/4)*log2(1/4)
               = -(0.75)*(-0.4150) - (0.25)*(-2.0)
               = 0.3113 + 0.5000 = 0.8113

Entropy(Right) = -(6/10)*log2(6/10) - (4/10)*log2(4/10)
               = -(0.6)*(-0.7370) - (0.4)*(-1.3219)
               = 0.4422 + 0.5288 = 0.9710

Weighted = (4/14)*0.8113 + (10/14)*0.9710 = 0.2318 + 0.6936 = 0.9254
IG = 0.9402 - 0.9254 = 0.0148
```

**Threshold T = 82.5**
- Left (<=82.5): D7(65,Y), D6(70,N), D9(70,Y), D11(70,Y), D13(75,Y), D3(78,Y), D5(80,Y), D10(80,Y) → 7Y, 1N
- Right (>82.5): D1(85,N), D2(90,N), D12(90,Y), D14(91,N), D8(95,N), D4(96,Y) → 2Y, 4N

```
Entropy(Left)  = -(7/8)*log2(7/8) - (1/8)*log2(1/8)
               = -(0.875)*(-0.1926) - (0.125)*(-3.0)
               = 0.1685 + 0.375 = 0.5436

Entropy(Right) = -(2/6)*log2(2/6) - (4/6)*log2(4/6)
               = -(0.3333)*(-1.5850) - (0.6667)*(-0.5850)
               = 0.5283 + 0.3900 = 0.9183

Weighted = (8/14)*0.5436 + (6/14)*0.9183 = 0.3106 + 0.3935 = 0.7041
IG = 0.9402 - 0.7041 = 0.2361
```

**Threshold T = 87.5**
- Left (<=87.5): D7(65,Y), D6(70,N), D9(70,Y), D11(70,Y), D13(75,Y), D3(78,Y), D5(80,Y), D10(80,Y), D1(85,N) → 7Y, 2N
- Right (>87.5): D2(90,N), D12(90,Y), D14(91,N), D8(95,N), D4(96,Y) → 2Y, 3N

```
Entropy(Left)  = -(7/9)*log2(7/9) - (2/9)*log2(2/9)
               = -(0.7778)*(-0.3625) - (0.2222)*(-2.1699)
               = 0.2820 + 0.4822 = 0.7642

Entropy(Right) = -(2/5)*log2(2/5) - (3/5)*log2(3/5)
               = 0.9710

Weighted = (9/14)*0.7642 + (5/14)*0.9710 = 0.4913 + 0.3468 = 0.8381
IG = 0.9402 - 0.8381 = 0.1021
```

**Threshold T = 90.5**
- Left (<=90.5): 7Y, 3N (adds D2=No, D12=Yes to previous Left)
- Right (>90.5): D14(91,N), D8(95,N), D4(96,Y) → 1Y, 2N

```
Entropy(Left)  = -(7/10)*log2(7/10) - (3/10)*log2(3/10) = 0.8813

Entropy(Right) = -(1/3)*log2(1/3) - (2/3)*log2(2/3)
               = -(0.3333)*(-1.5850) - (0.6667)*(-0.5850)
               = 0.5283 + 0.3900 = 0.9183

Weighted = (10/14)*0.8813 + (3/14)*0.9183 = 0.6295 + 0.1968 = 0.8263
IG = 0.9402 - 0.8263 = 0.1139
```

**Threshold T = 95.5**
- Left (<=95.5): D8(95,N) added → 7Y, 4N
- Right (>95.5): D4(96,Y) → 1Y, 0N

```
Entropy(Left)  = -(7/11)*log2(7/11) - (4/11)*log2(4/11) = 0.9456
Entropy(Right) = 0

Weighted = (11/14)*0.9456 + 0 = 0.7429 + 0 = 0.7429
IG = 0.9402 - 0.7429 = 0.1973
```

**Step 1.4d — Summary of Humidity thresholds**

| Threshold | IG     |
|-----------|--------|
| 67.5      | 0.0478 |
| 72.5      | 0.0148 |
| 82.5      | 0.2361 |
| 87.5      | 0.1021 |
| 90.5      | 0.1139 |
| 95.5      | 0.1973 |

Best threshold for Humidity: **T = 82.5** with IG = **0.2361**

---

### Step 1.5 — Information Gain for Categorical Feature: Wind

- Weak: D1(N),D3(Y),D4(Y),D5(Y),D8(N),D9(Y),D10(Y),D13(Y) → 6Y, 2N
- Strong: D2(N),D6(N),D7(Y),D11(Y),D12(Y),D14(N) → 3Y, 3N

```
Entropy(Weak)   = -(6/8)*log2(6/8) - (2/8)*log2(2/8)
                = -(0.75)*(-0.4150) - (0.25)*(-2.0)
                = 0.3113 + 0.5 = 0.8113

Entropy(Strong) = -(3/6)*log2(3/6) - (3/6)*log2(3/6)
                = 1.0

Weighted = (8/14)*0.8113 + (6/14)*1.0 = 0.4636 + 0.4286 = 0.8921
IG(Wind) = 0.9402 - 0.8921 = 0.0481
```

IG(Wind) = **0.0481 bits**

---

### Step 1.6 — Feature Comparison and Root Selection

| Feature             | Best Split          | IG     |
|---------------------|---------------------|--------|
| Outlook             | categorical (3-way) | 0.2467 |
| Temperature         | T <= 84             | 0.0702 |
| Humidity            | T <= 82.5           | 0.2361 |
| Wind                | categorical (2-way) | 0.0481 |

**Winner: Outlook with IG = 0.2467**

The root node splits on Outlook.

---

### Step 1.7 — Building the Tree: Outlook = Overcast Branch

D3(Y), D7(Y), D12(Y), D13(Y) → all Yes. **Leaf node: Yes.**

---

### Step 1.8 — Building the Tree: Outlook = Sunny Branch

Subset: D1(85,85,Weak,No), D2(80,90,Strong,No), D8(72,95,Weak,No), D9(69,70,Weak,Yes), D11(75,70,Strong,Yes)

2 Yes, 3 No.

```
Entropy(Sunny subset) = -(2/5)*log2(2/5) - (3/5)*log2(3/5) = 0.9710
```

Evaluate all features on this 5-example subset.

**Humidity on Sunny subset** (sorted): 70(Y), 70(Y), 85(N), 90(N), 95(N)

Candidate threshold: between 70 and 85 → T = 77.5

- Left (<=77.5): D9(70,Y), D11(70,Y) → 2Y, 0N → Entropy = 0
- Right (>77.5): D1(85,N), D2(90,N), D8(95,N) → 0Y, 3N → Entropy = 0

```
Weighted = (2/5)*0 + (3/5)*0 = 0
IG(Humidity, T=77.5) = 0.9710 - 0 = 0.9710
```

This is a perfect split. IG = **0.9710**

You do not need to evaluate other features — a perfect split is the maximum possible.

Outlook=Sunny splits on **Humidity <= 77.5**:
- Humidity <= 77.5: **Yes** (leaf)
- Humidity > 77.5: **No** (leaf)

---

### Step 1.9 — Building the Tree: Outlook = Rain Branch

Subset: D4(70,96,Weak,Y), D5(68,80,Weak,Y), D6(65,70,Strong,N), D10(75,80,Weak,Y), D14(71,91,Strong,N)

3 Yes, 2 No.

```
Entropy(Rain subset) = -(3/5)*log2(3/5) - (2/5)*log2(2/5) = 0.9710
```

**Wind on Rain subset:**
- Weak: D4(Y), D5(Y), D10(Y) → 3Y, 0N → Entropy = 0
- Strong: D6(N), D14(N) → 0Y, 2N → Entropy = 0

```
Weighted = 0
IG(Wind) = 0.9710 - 0 = 0.9710  (perfect split)
```

Outlook=Rain splits on **Wind**:
- Wind=Weak: **Yes** (leaf)
- Wind=Strong: **No** (leaf)

---

### Final Decision Tree (Entropy + Information Gain)

```
                        [Outlook]
                       /    |     \
              Sunny   /     |      \ Rain
                     /  Overcast    \
            [Humidity<=77.5]  Yes  [Wind]
             /        \            /    \
          Yes          No       Weak   Strong
        (<=77.5)    (>77.5)     Yes      No
```

Note that **Temperature was never selected** as the best feature at any node. Humidity and Wind dominated. Temperature carries some signal but less than other features in this dataset.

---

## Part 2: Gini Index and Gini Gain Method

### What Changes?

The criterion changes from Entropy/Information Gain to Gini Index/Gini Gain. The threshold-finding procedure is **identical** — sort, identify candidate splits, evaluate each one. Only the formula for measuring impurity changes.

### The Gini Index Formula

**Simple version:** Gini Index measures the probability that two randomly picked examples from a group have different labels. A pure group scores 0. Maximum impurity scores 0.5 (for binary classification).

**Technical version:**

```
Gini(node) = 1 - sum( P(class_i)^2 )

For binary classification:
Gini(node) = 1 - P(Yes)^2 - P(No)^2
```

Gini Gain for a split:

```
GiniGain(feature, T) = Gini(parent) - weighted_Gini(split)
```

---

### Step 2.1 — Compute Root Gini Index

```
P(Yes) = 9/14,  P(No) = 5/14

Gini(root) = 1 - (9/14)^2 - (5/14)^2
           = 1 - (0.6429)^2 - (0.3571)^2
           = 1 - 0.4133 - 0.1275
           = 0.4592
```

Root Gini = **0.4592**

---

### Step 2.2 — Gini Gain for Outlook

- Sunny (5): 2Y, 3N
- Overcast (4): 4Y, 0N
- Rain (5): 3Y, 2N

```
Gini(Sunny)    = 1 - (2/5)^2 - (3/5)^2 = 1 - 0.16 - 0.36 = 0.48
Gini(Overcast) = 1 - (4/4)^2 - 0 = 0
Gini(Rain)     = 1 - (3/5)^2 - (2/5)^2 = 0.48

Weighted = (5/14)*0.48 + (4/14)*0 + (5/14)*0.48
         = 0.1714 + 0 + 0.1714 = 0.3429

GiniGain(Outlook) = 0.4592 - 0.3429 = 0.1163
```

---

### Step 2.3 — Gini Gain for Temperature (Continuous)

The sorted values and candidate thresholds are the same as Part 1.

We evaluate only the most promising thresholds for space. The full procedure is identical.

**Threshold T = 64.5**
- Left: 1Y, 0N → Gini = 0
- Right: 8Y, 5N

```
Gini(Right) = 1 - (8/13)^2 - (5/13)^2
            = 1 - 0.3787 - 0.1479 = 0.4734

Weighted = (1/14)*0 + (13/14)*0.4734 = 0.4396
GiniGain = 0.4592 - 0.4396 = 0.0196
```

**Threshold T = 77.5**
- Left: 7Y, 3N → Gini = 1-(7/10)^2-(3/10)^2 = 1-0.49-0.09 = 0.42
- Right: 2Y, 2N → Gini = 1-(2/4)^2-(2/4)^2 = 1-0.25-0.25 = 0.5

```
Weighted = (10/14)*0.42 + (4/14)*0.5 = 0.3 + 0.1429 = 0.4429
GiniGain = 0.4592 - 0.4429 = 0.0163
```

**Threshold T = 84**
- Left: 9Y, 4N → Gini = 1-(9/13)^2-(4/13)^2 = 1-0.4793-0.0947 = 0.4260
- Right: 0Y, 1N → Gini = 0

```
Weighted = (13/14)*0.4260 + 0 = 0.3956
GiniGain = 0.4592 - 0.3956 = 0.0636
```

Best Temperature threshold by Gini: **T = 84**, GiniGain = **0.0636**

---

### Step 2.4 — Gini Gain for Humidity (Continuous)

Key threshold: T = 82.5 (was the best under Entropy too — let us confirm).

**Threshold T = 82.5**
- Left (<=82.5): 7Y, 1N
- Right (>82.5): 2Y, 4N

```
Gini(Left)  = 1 - (7/8)^2 - (1/8)^2 = 1 - 0.7656 - 0.0156 = 0.2188
Gini(Right) = 1 - (2/6)^2 - (4/6)^2 = 1 - 0.1111 - 0.4444 = 0.4444

Weighted = (8/14)*0.2188 + (6/14)*0.4444 = 0.1250 + 0.1905 = 0.3155
GiniGain = 0.4592 - 0.3155 = 0.1437
```

**Threshold T = 95.5**
- Left: 7Y, 4N → Gini = 1-(7/11)^2-(4/11)^2 = 1-0.4050-0.1322 = 0.4628... 

Wait, that is larger than the parent Gini — let us recheck:
```
7Y+4N = 11 examples
Gini(Left) = 1 - (7/11)^2 - (4/11)^2 = 1 - 0.4050 - 0.1322 = 0.4628
```

Actually that is slightly above parent due to rounding. Let us proceed precisely:
(7/11)^2 = 49/121 = 0.40496, (4/11)^2 = 16/121 = 0.13223
Gini(Left) = 1 - 0.40496 - 0.13223 = 0.46281

Right: 1Y, 0N → Gini = 0

```
Weighted = (11/14)*0.46281 + 0 = 0.36363
GiniGain = 0.4592 - 0.3636 = 0.0956
```

**Summary of Humidity thresholds under Gini:**

| Threshold | GiniGain |
|-----------|----------|
| 67.5      | ~0.02    |
| 72.5      | ~0.01    |
| 82.5      | 0.1437   |
| 87.5      | ~0.05    |
| 90.5      | ~0.06    |
| 95.5      | 0.0956   |

Best Humidity threshold: **T = 82.5**, GiniGain = **0.1437**

---

### Step 2.5 — Gini Gain for Wind

- Weak (8): 6Y, 2N → Gini = 1-(6/8)^2-(2/8)^2 = 1-0.5625-0.0625 = 0.375
- Strong (6): 3Y, 3N → Gini = 1-(3/6)^2-(3/6)^2 = 1-0.25-0.25 = 0.5

```
Weighted = (8/14)*0.375 + (6/14)*0.5 = 0.2143 + 0.2143 = 0.4286
GiniGain(Wind) = 0.4592 - 0.4286 = 0.0306
```

---

### Step 2.6 — Feature Comparison and Root Selection

| Feature             | Best Split          | GiniGain |
|---------------------|---------------------|----------|
| Outlook             | categorical (3-way) | 0.1163   |
| Temperature         | T <= 84             | 0.0636   |
| Humidity            | T <= 82.5           | 0.1437   |
| Wind                | categorical (2-way) | 0.0306   |

**Winner: Humidity with GiniGain = 0.1437**

This is different from the Entropy result where Outlook won. This is not unusual — the two criteria do not always agree on the root. They measure impurity differently.

---

### Step 2.7 — Split on Humidity <= 82.5

**Left branch (Humidity <= 82.5, 8 examples):**
D7(65,Y), D6(70,N), D9(70,Y), D11(70,Y), D13(75,Y), D3(78,Y), D5(80,Y), D10(80,Y)

7 Yes, 1 No.

```
Gini(Left) = 1 - (7/8)^2 - (1/8)^2 = 0.2188
```

This is low impurity. Continue splitting.

Evaluate features on this 8-example subset:

**Wind on Left subset:**
- Weak: D9(Y), D13(Y), D3(Y), D5(Y), D10(Y) → 5Y, 0N → Gini = 0
- Strong: D6(N), D11(Y) → Wait: D7(65,Y) — D7 has Wind=Strong

Let us recheck from the original dataset:
- D3: Overcast, 83, 78, Weak, Yes → in our subset: D3(78,Y,Weak)
- D5: Rain, 68, 80, Weak, Yes → D5(80,Y,Weak)
- D6: Rain, 65, 70, Strong, No → D6(70,N,Strong)
- D7: Overcast, 64, 65, Strong, Yes → D7(65,Y,Strong)
- D9: Sunny, 69, 70, Weak, Yes → D9(70,Y,Weak)
- D10: Rain, 75, 80, Weak, Yes → D10(80,Y,Weak)
- D11: Sunny, 75, 70, Strong, Yes → D11(70,Y,Strong)
- D13: Overcast, 81, 75, Weak, Yes → D13(75,Y,Weak)

Wind on Left:
- Weak: D3(Y), D5(Y), D9(Y), D10(Y), D13(Y) → 5Y, 0N → Gini = 0
- Strong: D6(N), D7(Y), D11(Y) → 2Y, 1N → Gini = 1-(2/3)^2-(1/3)^2 = 1-0.4444-0.1111 = 0.4444

```
Weighted = (5/8)*0 + (3/8)*0.4444 = 0.1667
GiniGain(Wind) = 0.2188 - 0.1667 = 0.0521
```

**Outlook on Left subset:**
- Overcast: D3(Y), D7(Y), D13(Y) → 3Y, 0N → Gini = 0
- Rain: D5(Y), D6(N), D10(Y) → 2Y, 1N → Gini = 0.4444
- Sunny: D9(Y), D11(Y) → 2Y, 0N → Gini = 0

```
Weighted = (3/8)*0 + (3/8)*0.4444 + (2/8)*0 = 0.1667
GiniGain(Outlook) = 0.2188 - 0.1667 = 0.0521
```

Tie between Wind and Outlook. We can use either. Let us use Wind (consistent with classic ID3 behavior when tied, to prefer simpler splits).

Wind=Weak: 5Y, 0N → **Leaf: Yes**
Wind=Strong: D6(N), D7(Y), D11(Y) → 2Y, 1N → still impure.

On {D6, D7, D11} — only Outlook and Temperature remain (Wind already used):

**Outlook:**
- Overcast: D7(Y) → 1Y → Gini = 0
- Rain: D6(N) → 1N → Gini = 0
- Sunny: D11(Y) → 1Y → Gini = 0

```
GiniGain(Outlook) = 0.4444 - 0 = 0.4444  (perfect split)
```

**Temperature:**
Values: D6(65,N), D7(64,Y), D11(75,Y) → sorted: 64(Y), 65(N), 75(Y)
Threshold 64.5: Left=D7(Y), Right=D6(N),D11(Y) → Gini(Right)=0.5
GiniGain = 0.4444 - (1/3)*0 - (2/3)*0.5 = 0.4444 - 0.3333 = 0.1111

Threshold 70: Left=D7(Y),D6(N) → Gini=0.5, Right=D11(Y) → Gini=0
GiniGain = 0.4444 - (2/3)*0.5 - 0 = 0.4444 - 0.3333 = 0.1111

Outlook wins with GiniGain = 0.4444. Split:
- Outlook=Overcast: **Yes**
- Outlook=Rain: **No**
- Outlook=Sunny: **Yes**

---

**Right branch (Humidity > 82.5, 6 examples):**
D1(85,N), D2(90,N), D4(96,Y), D8(95,N), D12(90,Y), D14(91,N)

2 Yes, 4 No.

```
Gini(Right) = 1 - (2/6)^2 - (4/6)^2 = 1 - 0.1111 - 0.4444 = 0.4444
```

Evaluate features on this 6-example subset:

**Outlook:**
- Sunny: D1(N), D2(N), D8(N) → 0Y, 3N → Gini = 0
- Overcast: D12(Y) → 1Y, 0N → Gini = 0
- Rain: D4(Y), D14(N) → 1Y, 1N → Gini = 0.5

```
Weighted = (3/6)*0 + (1/6)*0 + (2/6)*0.5 = 0.1667
GiniGain(Outlook) = 0.4444 - 0.1667 = 0.2778
```

**Humidity on this subset (continuous):**
Values: 85(N), 90(N), 90(Y), 91(N), 95(N), 96(Y)
Threshold 90.5: Left (<=90.5): D1(85,N),D2(90,N),D12(90,Y) → 1Y, 2N; Right(>90.5): D14(91,N),D8(95,N),D4(96,Y) → 1Y, 2N

Both sides are symmetric. Gini(Left)=Gini(Right) = 1-(1/3)^2-(2/3)^2 = 1-0.1111-0.4444 = 0.4444
No gain. GiniGain = 0.

Threshold 84.5 (between 85 and 90): Left=D1(85,N) → 0Y,1N → Gini=0; Right=D2(90,N),D12(90,Y),D14(91,N),D8(95,N),D4(96,Y) → 2Y,3N → Gini=0.48

```
Weighted = (1/6)*0 + (5/6)*0.48 = 0.4
GiniGain = 0.4444 - 0.4 = 0.0444
```

**Temperature on this subset:**
D1(85,N), D2(80,N), D8(72,N), D12(72,Y), D4(70,Y), D14(71,N)
Sorted: 70(Y), 71(N), 72(N), 72(Y), 80(N), 85(N)
Threshold 70.5: Left=D4(70,Y); Right=D14(71,N),D8(72,N),D12(72,Y),D2(80,N),D1(85,N) → 1Y,4N

Gini(Left)=0, Gini(Right)=1-(1/5)^2-(4/5)^2 = 1-0.04-0.64=0.32
Weighted=(1/6)*0+(5/6)*0.32 = 0.2667
GiniGain = 0.4444 - 0.2667 = 0.1778

Threshold 71.5: Left=D4(70,Y),D14(71,N)→1Y,1N→Gini=0.5; Right=D8,D12,D2,D1→1Y,3N→Gini=1-(1/4)^2-(3/4)^2=1-0.0625-0.5625=0.375

Weighted=(2/6)*0.5+(4/6)*0.375=0.1667+0.25=0.4167
GiniGain=0.4444-0.4167=0.0278

Best Temperature threshold: 70.5, GiniGain = 0.1778

Outlook wins this node with GiniGain = **0.2778**.

Split on Outlook:
- Sunny: D1(N), D2(N), D8(N) → **Leaf: No**
- Overcast: D12(Y) → **Leaf: Yes**
- Rain: D4(Y), D14(N) → still impure (1Y, 1N), need another split

On {D4(70,96,Weak,Y), D14(71,91,Strong,N)}:

**Wind:**
- Weak: D4(Y) → Gini = 0
- Strong: D14(N) → Gini = 0
GiniGain = 0.5 - 0 = 0.5 (perfect)

- Wind=Weak: **Yes**
- Wind=Strong: **No**

---

### Final Decision Tree (Gini Index + Gini Gain)

```
                        [Humidity <= 82.5?]
                         /               \
                       Yes                No
              [Wind?]                  [Outlook]
             /       \               /    |    \
          Weak      Strong        Sunny Overcast  Rain
          Yes    [Outlook?]        No    Yes    [Wind?]
                /    |    \                    /      \
            Overcast Rain Sunny             Weak    Strong
              Yes   No   Yes                Yes      No
```

---

## Summary and Key Takeaways

### How continuous features are handled — the full algorithm:

1. **Sort** all examples in the current node by the continuous feature value.
2. **Identify candidate thresholds** — midpoints between adjacent values where the class label changes.
3. **Evaluate each threshold** using your criterion (IG or GiniGain), treating it as a binary split: <= T goes left, > T goes right.
4. **Select the best threshold** for that feature. The feature's score for this round is the best score across all its thresholds.
5. **Compare across all features** (both categorical and continuous) and pick the overall winner.
6. **Record the threshold** — the split condition for a continuous feature is always of the form `feature <= T`.

### Entropy vs Gini — what differs:

| Aspect               | Entropy + IG           | Gini + GiniGain    |
|----------------------|------------------------|--------------------|
| Impurity formula     | Uses logarithms        | Uses squared probs |
| Pure node score      | 0                      | 0                  |
| Maximum impurity     | 1.0 (binary)           | 0.5 (binary)       |
| Computational cost   | Slower (log calls)     | Faster             |
| Root in our dataset  | Outlook                | Humidity           |
| Threshold finding    | Identical              | Identical          |
| Final trees          | May differ             | May differ         |

Both criteria optimize for purity. They rarely disagree dramatically, but they can select different root features and different split thresholds on the same dataset, as seen above.

### Why the trees differ:

Entropy penalizes impure nodes on a logarithmic scale, which makes it more sensitive to very impure nodes. Gini uses a quadratic penalty, which is a smoother measure. On this dataset, Entropy found Outlook slightly more informative at the root, while Gini found Humidity more discriminative at the root. Both trees are valid and will generalize similarly on clean data.

### Continuous features in practice:

Real-world datasets are mostly continuous. This is why scikit-learn's DecisionTreeClassifier handles continuous features by default — it implements exactly this threshold search procedure, just efficiently using numpy sorting. The `max_features` parameter controls how many features are considered at each split, and `min_samples_split` prevents splits on tiny subsets (like the T=84 Temperature split that put only 1 example in the right child).
