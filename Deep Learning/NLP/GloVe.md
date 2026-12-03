# GloVe: Global Vectors for Word Representation

## 1. The motivation behind GloVe

Word2Vec learns word embeddings by predicting words from their surrounding context.

GloVe takes a different approach: it uses **global word-context co-occurrence statistics** to learn word representations.

The central idea is:

> Words that share similar context relationships should have similar representations.

For example:
- `ice` frequently occurs near `cold`, `water`, and `snow`.
- `steam` frequently occurs near `hot`, `water`, and `vapor`.

These co-occurrence relationships contain semantic information that GloVe attempts to encode in lower-dimensional vectors.

### Word2Vec vs. GloVe

| Word2Vec | GloVe |
|---|---|
| Learns from local prediction tasks | Learns from global co-occurrence statistics |
| Processes context prediction examples | Constructs a co-occurrence matrix |
| Learns embeddings through a predictive objective | Learns embeddings through a weighted least-squares objective |

Both ultimately produce dense word embeddings.

## 2. Constructing the co-occurrence matrix

### 2.1 Context windows

Consider the sentence:

```text
The cat sat on the mat
```

Suppose the focus word is `sat` and the context window radius is 2.

The context words are:

```text
The cat [sat] on the mat
  ^   ^         ^   ^
```

The focus word is excluded.

A radius of 2 means up to two words on either side.

GloVe uses a symmetric context window.

### 2.2 Distance weighting

A context word closer to the focus word can receive a greater contribution than a distant word.

The original GloVe approach uses inverse-distance weighting:

$$
\text{Contribution}=\frac{1}{d}
$$

where $$d$$ is the distance between the focus and context words.

For example:

| Distance | Contribution |
|---:|---:|
| 1 | 1.0 |
| 2 | 0.5 |
| 3 | 0.333 |
| 4 | 0.25 |

These contributions are accumulated into the co-occurrence statistics.

### 2.3 Building the matrix

Let:

- $$i$$ represent a focus word.
- $$j$$ represent a context word.
- $$X_{ij}$$ represent how frequently context word $$j$$ occurs around focus word $$i$$.

The co-occurrence matrix is:

$$
X\in\mathbb{R}^{V\times V}
$$

where $$V$$ is the vocabulary size.

Illustrative matrix:

| Focus / Context | ice | steam | water | cold | hot |
|---|---:|---:|---:|---:|---:|
| ice | 0 | 2 | 10 | 8 | 1 |
| steam | 2 | 0 | 9 | 1 | 8 |
| water | 10 | 9 | 0 | 6 | 5 |
| cold | 8 | 1 | 6 | 0 | 1 |
| hot | 1 | 8 | 5 | 1 | 0 |

For example:

$$
X_{\text{ice},\text{water}}=10
$$

This means `water` occurred around `ice` with an accumulated co-occurrence value of 10.

The matrix is generally sparse because most vocabulary pairs never occur within the chosen context window.

### 2.4 Sparse storage

A dense matrix requires $$V^2$$ entries.

For a vocabulary of 100,000 words:

$$
100,000^2=10^{10}
$$

That is 10 billion possible entries.

Most of these entries are zero.

Instead of storing the entire matrix, GloVe implementations store only non-zero co-occurrence entries, using sparse representations such as COO or CSR.

This is a storage optimization. It does not change the underlying co-occurrence information.

## 3. Why the co-occurrence matrix is not enough

The matrix represents each word using a vector with $$V$$ dimensions.

For example, if the vocabulary contains 100,000 words, each word's co-occurrence representation has 100,000 dimensions.

This representation is:
- High-dimensional.
- Sparse.
- Expensive to use directly in downstream applications.

We want a compact, dense representation instead.

For example:

$$
100,000\text{-dimensional}
\longrightarrow
300\text{-dimensional}
$$

This is where embedding learning comes in.

## 4. GloVe's embedding architecture

GloVe maintains two embedding tables:

1. Focus-word embeddings.
2. Context-word embeddings.

Each vocabulary word has a vector in both tables.

For a word $$i$$:

$$
w_i\in\mathbb{R}^{d}
$$

For a context word $$j$$:

$$
\tilde w_j\in\mathbb{R}^{d}
$$

Here, $$d$$ is the embedding dimension, commonly 50, 100, 200, or 300.

### Why two embedding tables?

A word participates in two different roles:

- As the focus word.
- As the context word.

GloVe learns separate representations for these roles.

These are not two different meanings of the word. They are two role-specific parameter vectors.

Both tables are trainable.

### Initialization

The embedding vectors are initialized with small random values.

They are not extracted directly from the co-occurrence matrix.

The training process gradually adjusts them to encode useful relationships.

## 5. Predicting co-occurrence statistics

For an observed pair $$ (i,j) $$, GloVe calculates the dot product between the focus and context vectors:

$$
w_i^T\tilde w_j
$$

The dot product measures their learned compatibility.

For our illustrative 3-dimensional vectors:

$$
w_{\text{ice}}=
\begin{bmatrix}
0.1\\
0.2\\
0.3
\end{bmatrix}
$$

$$
\tilde w_{\text{water}}=
\begin{bmatrix}
0.4\\
0.1\\
0.2
\end{bmatrix}
$$

The dot product is:

$$
(0.1)(0.4)+(0.2)(0.1)+(0.3)(0.2)
$$

$$
=0.04+0.02+0.06=0.12
$$

Therefore:

$$
w_{\text{ice}}^T\tilde w_{\text{water}}=0.12
$$

### Matrix dimensions

If the embedding dimension is 300:

$$
w_i^T:(1\times300)
$$

$$
\tilde w_j:(300\times1)
$$

Their multiplication produces:

$$
(1\times300)(300\times1)=(1\times1)
$$

The result is a scalar.

## 6. Why logarithmic co-occurrence?

Raw co-occurrence counts can vary enormously.

For example:

| Co-occurrence count | Natural logarithm |
|---:|---:|
| 10 | 2.30 |
| 100 | 4.61 |
| 1,000 | 6.91 |
| 10,000 | 9.21 |
| 100,000 | 11.51 |
| 1,000,000 | 13.82 |

Instead of directly predicting $$X_{ij}$$, GloVe predicts:

$$
\log(X_{ij})
$$

The logarithm compresses the numerical scale.

This prevents very large raw counts from dominating the regression target simply because of their magnitude.

It is a scale transformation, not a storage optimization.

## 7. Bias terms

GloVe introduces two scalar bias parameters:

- $$b_i$$: focus-word bias.
- $$\tilde b_j$$: context-word bias.

The prediction equation becomes:

$$
\boxed{
\hat y_{ij}
=
w_i^T\tilde w_j+b_i+\tilde b_j
}
$$

The biases account for individual word-frequency tendencies that are not necessarily captured by the vector interaction.

For example, some words occur frequently across many contexts. Their frequency-related effects should not have to be represented entirely through the embedding dot product.

Both biases are trainable parameters.

They are not hyperparameters because their values are learned from the data.

## 8. The prediction target

For every observed pair:

$$
y_{ij}=\log(X_{ij})
$$

The model predicts:

$$
\hat y_{ij}=w_i^T\tilde w_j+b_i+\tilde b_j
$$

The objective is to make:

$$
\hat y_{ij}\approx y_{ij}
$$

For example, if:

$$
X_{\text{ice},\text{water}}=10
$$

then:

$$
y_{\text{ice},\text{water}}=\log(10)\approx2.303
$$

If the model predicts 0.12, it has a substantial prediction error.

## 9. The weighting function

Not all co-occurrence observations should have equal influence.

Consider two types of pairs:

- A meaningful pair with a moderate co-occurrence count.
- An extremely frequent pair involving common words such as `the` and `is`.

If we simply use raw frequency as the weight, extremely frequent pairs can dominate training.

GloVe addresses this with a weighting function:

$$
f(X_{ij})=
\begin{cases}
\left(\frac{X_{ij}}{x_{\max}}\right)^\alpha
& X_{ij}<x_{\max}\\
1 & X_{ij}\geq x_{\max}
\end{cases}
$$

Here:

- $$x_{\max}$$ is a frequency threshold.
- $$\alpha$$ controls how quickly the weight increases.

Typical values:

$$
x_{\max}=100,\qquad \alpha=0.75
$$

Example:

| Count | Weight |
|---:|---:|
| 1 | 0.032 |
| 5 | 0.106 |
| 10 | 0.178 |
| 25 | 0.354 |
| 50 | 0.595 |
| 100 | 1.000 |
| 1,000 | 1.000 |

The function has two important properties:

1. Less frequent pairs receive lower weights, reducing the influence of potentially noisy observations.
2. Once a pair reaches the threshold, its weight is capped at 1.

The cap prevents extremely frequent pairs from receiving unlimited influence.

**Important distinction:** The weighting function controls how much each observation contributes to the loss. It does not directly make two word vectors more similar.

## 10. The complete GloVe objective

We now have all the components.

Prediction:

$$
\hat y_{ij}
=
w_i^T\tilde w_j+b_i+\tilde b_j
$$

Target:

$$
y_{ij}=\log(X_{ij})
$$

Weight:

$$
f(X_{ij})
$$

The weighted squared error for one pair is:

$$
J_{ij}
=
f(X_{ij})
\left(
w_i^T\tilde w_j+b_i+\tilde b_j-\log(X_{ij})
\right)^2
$$

The complete objective is:

$$
\boxed{
J=
\sum_{i,j:X_{ij}>0}
f(X_{ij})
\left(
w_i^T\tilde w_j+b_i+\tilde b_j-\log(X_{ij})
\right)^2
}
$$

The summation is over observed, non-zero co-occurrence pairs.

Why only non-zero pairs?

Because:

$$
\log(0)
$$

is undefined.

Additionally, the sparse representation allows us to avoid processing the enormous number of unobserved pairs.

### What is trainable?

| Component | Trainable? |
|---|---|
| Focus embeddings $$w_i$$ | Yes |
| Context embeddings $$\tilde w_j$$ | Yes |
| Focus biases $$b_i$$ | Yes |
| Context biases $$\tilde b_j$$ | Yes |
| Co-occurrence counts $$X_{ij}$$ | No |
| Weighting function parameters | Hyperparameters, selected beforehand |

## 11. Understanding one training example

Consider the pair:

```text
Focus word:   ice
Context word: water
Co-occurrence: 10
```

Using our illustrative initialization:

$$
w_{\text{ice}}=[0.1,0.2,0.3]
$$

$$
\tilde w_{\text{water}}=[0.4,0.1,0.2]
$$

Assume both biases are initially zero.

### Step 1: Calculate the prediction

$$
\hat y_{ij}=0.12
$$

### Step 2: Calculate the target

$$
y_{ij}=\log(10)\approx2.303
$$

### Step 3: Calculate squared error

$$
e_{ij}=(0.12-2.303)^2
$$

$$
e_{ij}\approx4.766
$$

### Step 4: Calculate the weight

$$
f(10)=\left(\frac{10}{100}\right)^{0.75}
$$

$$
f(10)\approx0.178
$$

### Step 5: Calculate weighted loss

$$
J_{ij}=0.178\times4.766
$$

$$
\boxed{J_{ij}\approx0.848}
$$

This pair contributes approximately 0.848 to the overall training objective.

The model's job is to reduce the total objective across all observed pairs.

## 12. How gradient descent updates the parameters

The objective is differentiable, so we can calculate gradients for the trainable parameters.

Define the prediction error:

$$
e_{ij}=\hat y_{ij}-\log(X_{ij})
$$

For one observed pair, the gradients are:

### Focus embedding

$$
\boxed{
\frac{\partial J_{ij}}{\partial w_i}
=
2f(X_{ij})e_{ij}\tilde w_j
}
$$

### Context embedding

$$
\boxed{
\frac{\partial J_{ij}}{\partial \tilde w_j}
=
2f(X_{ij})e_{ij}w_i
}
$$

Notice the symmetry:

- The focus-vector gradient depends on the context vector.
- The context-vector gradient depends on the focus vector.

### Focus bias

$$
\boxed{
\frac{\partial J_{ij}}{\partial b_i}
=
2f(X_{ij})e_{ij}
}
$$

### Context bias

$$
\boxed{
\frac{\partial J_{ij}}{\partial \tilde b_j}
=
2f(X_{ij})e_{ij}
}
$$

Both biases receive the same gradient contribution for this pair.

### Why update both embedding vectors?

The prediction depends on both vectors:

$$
w_i^T\tilde w_j
$$

Changing either vector can change the prediction.

Therefore, both vectors must be updated to minimize the loss.

The same principle applies to the two biases.

## 13. Gradient contributions across multiple pairs

A word participates in multiple focus-context relationships.

Suppose `ice` has observed co-occurrences with 500 different context words.

Its focus embedding receives gradient contributions from all 500 pairs.

$$
\frac{\partial J}{\partial w_{\text{ice}}}
=
\sum_{j\in C(\text{ice})}
\frac{\partial J_{\text{ice},j}}
{\partial w_{\text{ice}}}
$$

Here, $$C(\text{ice})$$ is the set of observed context words associated with `ice`.

The same principle applies to context embeddings and biases.

Each observed pair contributes to the gradients of its corresponding parameters.

## 14. Mini-batch training

A large vocabulary can produce millions of non-zero co-occurrence pairs.

Processing every pair in one batch can require substantial memory.

Instead, training uses mini-batches of co-occurrence entries.

Suppose there are 5,000 pairs involving `ice`:

```text
Batch 1: Pairs     1–1,000
Batch 2: Pairs 1,001–2,000
Batch 3: Pairs 2,001–3,000
Batch 4: Pairs 3,001–4,000
Batch 5: Pairs 4,001–5,000
```

In practice, batches are generally formed from the entire collection of non-zero co-occurrence entries, so a batch can contain pairs involving many different focus words.

The training process for a batch is:

1. Load a batch of observed pairs.
2. Calculate predictions.
3. Calculate weighted losses.
4. Calculate gradients.
5. Update the corresponding parameters.
6. Process the next batch.

Mini-batching makes memory usage more manageable and supports scalable training.

## 15. The optimizer

The gradients tell us how the parameters should change.

An optimizer performs the actual parameter updates.

GloVe commonly uses **AdaGrad**, an adaptive gradient optimizer.

Unlike plain gradient descent, AdaGrad maintains an accumulated history of squared gradients for each parameter.

A simplified update is:

$$
G_t=G_{t-1}+g_t^2
$$

$$
\theta_{t+1}
=
\theta_t-
\frac{\eta}{\sqrt{G_t}+\epsilon}g_t
$$

Where:

- $$\theta$$ is a trainable parameter.
- $$g_t$$ is its current gradient.
- $$G_t$$ is the accumulated squared-gradient history.
- $$\eta$$ is the learning rate.
- $$\epsilon$$ prevents division by zero.

This allows the effective learning rate to adapt separately for different parameters.

The optimizer updates embeddings and biases, not the fixed co-occurrence counts.

## 16. What happens after training?

After optimization, we have two learned embedding vectors for every vocabulary word:

$$
w_i
$$

and

$$
\tilde w_i
$$

A common way to construct the final word embedding is to add them:

$$
\boxed{v_i=w_i+\tilde w_i}
$$

Some implementations use the focus vector alone, but summing the two is common.

The resulting vector is the compact representation used in downstream tasks.

For example, with a 300-dimensional embedding:

```text
ice   -> [0.12, -0.34, 0.56, ...]  (300 dimensions)
water -> [0.18, -0.29, 0.49, ...]  (300 dimensions)
steam -> [-0.42, 0.61, 0.15, ...] (300 dimensions)
```

These vectors can be used for:
- Semantic similarity.
- Clustering.
- Information retrieval.
- Text classification.
- Other NLP applications.

## 17. Complete GloVe pipeline

```text
                  CORPUS
                     |
                     v
          Tokenization and vocabulary
                     |
                     v
           Define context windows
                     |
                     v
        Build global co-occurrence data
                     |
                     v
        Store non-zero co-occurrence pairs
                     |
                     v
          Initialize embedding tables
             and bias parameters
                     |
                     v
          Load a mini-batch of pairs
                     |
                     v
             Calculate prediction
                     |
                     v
          Compare with log(X_ij)
                     |
                     v
          Calculate weighted loss
                     |
                     v
             Calculate gradients
                     |
                     v
           Update embeddings/biases
                     |
                     v
             Process next batch
                     |
                     v
              Repeat training
                     |
                     v
          Combine learned embeddings
                     |
                     v
             FINAL WORD VECTORS
```

## 18. The mental model to retain

GloVe is fundamentally a weighted regression problem over global word-context statistics.

Its essential logic is:

1. Build a global representation of word-context relationships through co-occurrence statistics.
2. Replace sparse, high-dimensional word representations with compact, dense embedding vectors.
3. Use the dot product between focus and context vectors to predict the logarithm of their co-occurrence count.
4. Use biases to account for individual word-frequency tendencies.
5. Use a weighting function to control the influence of different observations.
6. Minimize weighted squared error using gradient-based optimization.
7. Combine the learned focus and context vectors to obtain final word embeddings.

**The central equation to remember:**

$$
\boxed{
J=
\sum_{i,j:X_{ij}>0}
f(X_{ij})
\left(
w_i^T\tilde w_j+b_i+\tilde b_j-\log(X_{ij})
\right)^2
}
$$

Everything in GloVe's training process follows from this objective.
