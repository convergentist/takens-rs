# From Limit Order Book to Recurrence Plot

This document describes, step by step, how `takens-rp` transforms a parquet
file containing L2 limit order book snapshots into a recurrence plot image.

---

## 1. The Limit Order Book as a Dynamical State

A limit order book (LOB) is a price-indexed queue of resting buy orders
(bids) and sell orders (asks). At any instant, the book can be described by
two ordered lists of (price, volume) pairs:

$$
\text{Bids}: \{(p^b_0, v^b_0),\; (p^b_1, v^b_1),\; \dots,\; (p^b_{k-1}, v^b_{k-1})\}
\quad\text{sorted } p^b_0 > p^b_1 > \dots
$$

$$
\text{Asks}: \{(p^a_0, v^a_0),\; (p^a_1, v^a_1),\; \dots,\; (p^a_{k-1}, v^a_{k-1})\}
\quad\text{sorted } p^a_0 < p^a_1 < \dots
$$

where $k$ is the number of retained levels per side. Level 0 on each side
is the best quote (best bid, best ask). The **mid-price** is

$$
m = \frac{p^b_0 + p^a_0}{2}
$$

A single snapshot of the full book at depth $k$ contains $4k$ scalar values
($k$ prices and $k$ volumes per side). We treat this snapshot as a single
point in a $4k$-dimensional state space. The sequence of snapshots over
time forms a **trajectory** through that space — the dynamical object from
which we construct the recurrence plot.

---

## 2. Input Format — The Delta Stream

The parquet file does not store full snapshots at every tick. Instead it
stores a **delta stream**: at each timestamp, only the levels that changed
are recorded. A row with `size = 0` signals that a level was removed.

| Column         | Type     | Description                          |
|----------------|----------|--------------------------------------|
| `timestamp_ns` | `UInt64` | Nanosecond-precision epoch timestamp |
| `side`         | `Utf8`   | `"bid"` or `"ask"`                   |
| `level`        | `UInt64` | Positional index (0 = best quote)    |
| `price`        | `Float64`| Price at that level                  |
| `size`         | `Float64`| Volume; `0.0` = deletion             |

---

## 3. Stage 1 — Ingest

The parquet file is read into a sequence of **delta batches**, each
grouping all rows that share the same timestamp:

$$
\text{batches} = \bigl\{(t_1, \Delta_1),\; (t_2, \Delta_2),\; \dots,\; (t_M, \Delta_M)\bigr\}
$$

where $\Delta_i$ is the set of `(side, level, price, size)` updates at time
$t_i$, and $t_1 < t_2 < \dots < t_M$.

---

## 4. Stage 2 — Book Reconstruction

A running accumulator maintains the full book state as two ordered maps:

$$
\mathcal{B}(t): \text{level} \mapsto (p, v)
\qquad
\mathcal{A}(t): \text{level} \mapsto (p, v)
$$

At each timestamp $t_i$, the delta batch $\Delta_i$ is applied:

- If `size > 0`: upsert the entry at `(side, level)`.
- If `size = 0`: remove the entry at `(side, level)`.

After applying the batch, the accumulator attempts to emit a valid
snapshot. A snapshot is **valid** if and only if:

1. Both sides have at least $k$ populated levels.
2. The book is not crossed: $p^b_0 < p^a_0$.

The output of this stage is a sequence of $N$ valid, depth-truncated
snapshots:

$$
\mathbf{S} = \bigl\{S(1),\; S(2),\; \dots,\; S(N)\bigr\}
$$

where each $S(t)$ is a full book state with exactly $k$ levels per side.

---

## 5. Stage 3 — Dual-Subspace Relative Vectorization

Each snapshot $S(t)$ is mapped to two vectors, forming a **dual-subspace
representation** that separates price-grid geometry from volume profile.

### 5.1 Price Subspace

Each level's price is expressed as its distance from the mid-price in
**basis points** (1 bps = 0.01%):

$$
\delta p^b_\ell = \frac{p^b_\ell - m}{m} \times 10\,000
\qquad
\delta p^a_\ell = \frac{p^a_\ell - m}{m} \times 10\,000
$$

Bid components are negative (below mid), ask components are positive. The
price vector is the concatenation:

$$
\mathbf{p}(t) = \bigl[\delta p^b_0,\; \dots,\; \delta p^b_{k-1},\;
\delta p^a_0,\; \dots,\; \delta p^a_{k-1}\bigr] \;\in\; \mathbb{R}^{2k}
$$

### 5.2 Volume Subspace

Each level's volume is expressed as a fraction of the total visible depth
across all $2k$ levels:

$$
V_{\text{total}} = \sum_{\ell=0}^{k-1} v^b_\ell + \sum_{\ell=0}^{k-1} v^a_\ell
$$

$$
\hat{v}^b_\ell = \frac{v^b_\ell}{V_{\text{total}}}
\qquad
\hat{v}^a_\ell = \frac{v^a_\ell}{V_{\text{total}}}
$$

The volume vector is:

$$
\mathbf{v}(t) = \bigl[\hat{v}^b_0,\; \dots,\; \hat{v}^b_{k-1},\;
\hat{v}^a_0,\; \dots,\; \hat{v}^a_{k-1}\bigr] \;\in\; \mathbb{R}^{2k}
$$

By construction, $\sum_i \mathbf{v}(t)_i = 1$ — the volume vector lies on
the probability simplex.

### 5.3 Why Separate?

Prices in bps range from single digits to hundreds; normalized volumes are
fractions in $[0, 1]$. If concatenated into a single $\mathbb{R}^{4k}$
vector, the Euclidean distance would be dominated by the price components.
Separating them allows independent normalization and explicit control over
their relative contribution to the recurrence structure.

---

## 6. Stage 4 — Pairwise Distance Matrices

Two distance matrices are computed independently using the Euclidean (L2)
norm.

### 6.1 Price Distance

$$
D_{\text{price}}(i, j) = \lVert \mathbf{p}(i) - \mathbf{p}(j) \rVert_2
= \sqrt{\sum_{\ell=0}^{2k-1} \bigl(\mathbf{p}(i)_\ell - \mathbf{p}(j)_\ell\bigr)^2}
$$

### 6.2 Volume Distance

$$
D_{\text{vol}}(i, j) = \lVert \mathbf{v}(i) - \mathbf{v}(j) \rVert_2
= \sqrt{\sum_{\ell=0}^{2k-1} \bigl(\mathbf{v}(i)_\ell - \mathbf{v}(j)_\ell\bigr)^2}
$$

### 6.3 Normalization and Combination

Each matrix is normalized to $[0, 1]$ by dividing by its global maximum:

$$
\hat{D}_{\text{price}}(i,j) = \frac{D_{\text{price}}(i,j)}{\max_{i,j}\, D_{\text{price}}}
\qquad
\hat{D}_{\text{vol}}(i,j) = \frac{D_{\text{vol}}(i,j)}{\max_{i,j}\, D_{\text{vol}}}
$$

The combined distance matrix is a convex combination controlled by
$\alpha \in [0, 1]$:

$$
\boxed{
D(i,j) = \alpha \cdot \hat{D}_{\text{price}}(i,j)
\;+\; (1 - \alpha) \cdot \hat{D}_{\text{vol}}(i,j)
}
$$

| $\alpha$ | Interpretation                   |
|----------|----------------------------------|
| $1.0$    | Pure price-grid recurrence       |
| $0.0$    | Pure volume-profile recurrence   |
| $0.5$    | Equal weighting (default)        |

This is the **Option B** design: two independently normalized subspaces
combined with a tunable weighting, enabling ablation studies that
disentangle which aspect of the book drives recurrence.

### 6.4 Complexity

$D$ is symmetric with zero diagonal. Only the upper triangle is computed
and stored:

$$
\frac{N(N-1)}{2} \text{ entries}
$$

Each entry requires one $2k$-dimensional L2 norm evaluation per subspace.
For $N = 4000$ and $k = 20$, that is $\sim 8 \times 10^6$ pairs, each
involving two 40-dimensional norm computations. This runs in under one
second on a single machine with row-level parallelism via `rayon`.

---

## 7. Stage 5 — The Recurrence Plot Image

The combined distance matrix $D \in \mathbb{R}^{N \times N}$ is mapped to
a grayscale image.

### 7.1 Continuous RP (Grayscale)

Normalize $D$ to $[0, 1]$ and map to 8-bit pixel intensity:

$$
\text{pixel}(i, j) = \left\lfloor \frac{D(i,j)}{\max D} \times 255 + 0.5 \right\rfloor
$$

| Pixel value | Meaning                                  |
|-------------|------------------------------------------|
| 0 (black)   | $D = 0$ — identical book states          |
| 255 (white) | $D = \max D$ — maximally dissimilar pair |

The main diagonal is always black (self-recurrence). The image is
symmetric about this diagonal.

### 7.2 Binary RP (Black and White)

A threshold $\varepsilon$ is applied to the normalized distance matrix to
produce a binary recurrence matrix:

$$
R(i,j) =
\begin{cases}
1 & \text{if } \hat{D}(i,j) < \varepsilon \\
0 & \text{otherwise}
\end{cases}
$$

This is rendered as a black-and-white image: black pixels are recurrence
points ($R = 1$), white pixels are non-recurrent ($R = 0$). The binary RP
is the classical form used in Recurrence Quantification Analysis (RQA).

---

## 8. Recurrence Quantification Analysis

The binary recurrence matrix $R$ supports computation of standard RQA
metrics that quantify the dynamical structure of the LOB trajectory.

| Metric | Symbol | Definition |
|---|---|---|
| Recurrence Rate | $\text{RR}$ | Fraction of recurrent pairs in the upper triangle |
| Determinism | $\text{DET}$ | Fraction of recurrence points on diagonal lines $\geq l_{\min}$ |
| Longest Diagonal | $L_{\max}$ | Length of the longest diagonal line (excluding the LOI) |
| Laminarity | $\text{LAM}$ | Fraction of recurrence points on vertical lines $\geq v_{\min}$ |
| Trapping Time | $\text{TT}$ | Mean length of vertical lines $\geq v_{\min}$ |
| Entropy | $\text{ENTR}$ | Shannon entropy of the diagonal-line-length distribution |

---

## 9. End-to-End Summary

$$
\underbrace{\text{Parquet}}_{\text{delta stream}}
\;\xrightarrow{\text{ingest}}\;
\underbrace{\{(t_i, \Delta_i)\}}_{\text{batches}}
\;\xrightarrow{\text{reconstruct}}\;
\underbrace{\{S(1), \dots, S(N)\}}_{\text{LOB snapshots}}
\;\xrightarrow{\text{vectorize}}\;
\underbrace{\{(\mathbf{p}(t), \mathbf{v}(t))\}}_{\mathbb{R}^{2k} \times \mathbb{R}^{2k}}
$$

$$
\xrightarrow{\text{distance}}\;
\underbrace{D \in \mathbb{R}^{N \times N}}_{\alpha\text{-combined}}
\;\xrightarrow{\text{render}}\;
\underbrace{\text{PNG}}_{\text{N} \times \text{N grayscale}}
$$

The entire pipeline is a composition of pure transformations (except the
stateful book accumulator in stage 2). Each stage has a well-defined input
and output type, and the only free parameters are:

- $k$ — book depth (number of levels per side)
- $\alpha$ — subspace weighting
- $\varepsilon$ — recurrence threshold (for binary RP / RQA only)
