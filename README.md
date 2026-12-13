# Isomap from scratch: geodesic distances and nonlinear dimensionality reduction

This is an implementation of **Isomap** written from scratch with NumPy and SciPy, plus a
study of the differential geometry behind it. Isomap builds a k-nearest-neighbor graph,
approximates geodesic distances with shortest paths, and recovers low-dimensional
coordinates with classical MDS.

The project has two experiments:

1. **Swiss Roll.** On a surface where the true geodesics are known in closed form, I measure
   how closely the graph and the 2D embedding reproduce them.
2. **Credit-card default data.** On 12 billing and payment variables, I compare Isomap with
   PCA for local structure preservation and for downstream classification.

📄 Full report (Spanish, 20 pages): [`report/Isomap.pdf`](report/Isomap.pdf)

## 1. Swiss Roll: recovering the intrinsic geometry

![Swiss Roll](figures/swiss-roll.png)

The surface is parametrized as (u cos u, v, u sin u) with u ∈ [1.5π, 4.5π]. Points are
sampled uniformly in arc length, so the theoretical unrolling (s, v) is exact and gives
true geodesic distances to compare against.

| Points | k  | Graph distance error | 2D embedding error |
|-------:|---:|---------------------:|-------------------:|
| 1000   | 10 | 4.75 %               | 4.56 %             |
| 1000   | 15 | 1.79 %               | 1.72 %             |
| 500    | 10 | 25.25 %              | 26.06 %            |

*Relative error in Frobenius norm against the true geodesic distances.*

The two marked points are 6.23 apart in ℝ³ but lie on different turns of the roll, with a
true geodesic distance of 48.66. The graph path measures 50.90 and their distance in the
2D embedding is 50.88, so Isomap keeps the turns apart. With too few points per
neighborhood (500 points, k = 10), the approximation breaks down.

## 2. Credit-card default data: Isomap vs. PCA

![Credit embedding](figures/isomap-credito.png)

I sampled 2,000 clients (stratified) from the UCI *Default of Credit Card Clients* dataset
and split them 70/30. Isomap is fit on the training set, and test points are embedded with
an out-of-sample geodesic extension. Classification uses logistic regression.

| Representation | Trustworthiness T(10) | ROC AUC | Average precision |
|----------------|----------------------:|--------:|------------------:|
| Original 12D   | —                     | 0.695   | 0.384             |
| PCA 2D         | 0.870                 | 0.639   | 0.300             |
| Isomap 2D      | **0.883**             | 0.537   | 0.223             |

Isomap preserves local neighborhoods slightly better than PCA, but those neighborhoods
carry less information about default risk. Better geometry does not automatically make
features more predictive.

## Implementation highlights

- A symmetric k-NN graph (`cKDTree` + sparse CSR), with a connectivity check before
  running Dijkstra.
- Double centering of the squared geodesic matrix, keeping only the top two eigenpairs
  (`scipy.linalg.eigh(subset_by_index=…)`).
- Out-of-sample projection: geodesics from a new point are routed through its k nearest
  training points, then mapped with the landmark MDS formula.
- Fixed seeds throughout: every number above is reproduced exactly by the scripts.

## Repository layout

```
src/swiss_roll.py         Swiss Roll experiment → figures/swiss-roll.pdf
src/isomap_credito.py     Credit experiment → results/metricas_credito.csv, figures/isomap-credito.pdf
src/Swiss_Roll.ipynb      Notebook version of the Swiss Roll experiment, with outputs
data/                     UCI Default of Credit Card Clients (.xls)
results/                  Metrics CSV
figures/                  Figures (PDF + PNG)
report/Isomap.pdf         Full write-up (Spanish)
```

## Running

```bash
pip install -r requirements.txt
python src/swiss_roll.py
python src/isomap_credito.py          # options: --k 10, --salida path.csv
```

Code comments and printed output are in Spanish.

## Data

Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository,
[doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H), CC BY 4.0.

## Reference

Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000). A global geometric framework for
nonlinear dimensionality reduction. *Science*, 290(5500), 2319–2323.

---

Final project for the Geometry course, Universidad del Rosario, 2026.
