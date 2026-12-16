# Base · s ⊙ X (learned) + f(X) · step 20,000

We used 16 fixed validation sequences, 1024 tokens each (seed 1729). CPU FP32 inference on an unchanged trained checkpoint.

The linear branch is **s ⊙ X (learned)**. f(X) is measured after its learned output **LayerNorm**. The nonlinear input uses RMSNorm.

X is the attention input after the block input LayerNorm. Its shared affine scale is not the extra identity-only s vector; both are labelled separately in the raw scale data.

Token histograms use L2 norms across embedding features. Sequence plots use Frobenius norms across tokens and features. The common /2 cancels from the requested ratio.

**A larger branch norm does not establish better predictions.** The denominator is the sum of branch norms, not the norm of their sum; alignment and cancellation also matter. Token samples are correlated, so this is descriptive analysis, not a significance test.

| Layer | Mean linear L2 | Mean f(X) L2 | Share median | Share 5–95% | Tokens with linear norm > nonlinear |
|---:|---:|---:|---:|---|---:|
| 1 | 10.123 | 34.433 | 0.225 | 0.208–0.253 | 0.0% |
| 2 | 24.922 | 33.063 | 0.429 | 0.417–0.449 | 0.0% |
| 3 | 33.359 | 35.443 | 0.485 | 0.477–0.494 | 1.4% |
| 4 | 28.069 | 44.025 | 0.389 | 0.374–0.406 | 0.0% |
| 5 | 24.416 | 43.996 | 0.356 | 0.342–0.378 | 0.0% |
| 6 | 25.359 | 42.702 | 0.371 | 0.361–0.388 | 0.0% |
| 7 | 28.343 | 40.845 | 0.410 | 0.393–0.424 | 0.0% |
| 8 | 23.641 | 42.141 | 0.356 | 0.338–0.390 | 0.0% |
| 9 | 22.670 | 42.561 | 0.348 | 0.332–0.362 | 0.0% |
| 10 | 20.253 | 39.849 | 0.337 | 0.326–0.349 | 0.0% |
| 11 | 21.603 | 38.806 | 0.357 | 0.346–0.372 | 0.0% |
| 12 | 22.763 | 37.165 | 0.379 | 0.354–0.407 | 0.0% |

![relative share histograms](relative_share_histograms.png)

![branch norm histograms](branch_norm_histograms.png)

![scale magnitude histograms](scale_magnitude_histograms.png)

![sequence shares](sequence_shares.png)

[Layer summary](layer_summary.csv) · [Sequence norms](sequence_norms.csv) · [Sample offsets and provenance](analysis.json) · [Scale vectors](scale_vectors.npz) · [Token measurements](branch_samples.npz)

The NumPy archive `branch_samples.npz` contains `samples` indexed by sequence, layer, token and metric. The four metrics are linear L2, nonlinear L2, linear share and cosine alignment. The scale archive contains signed vectors. Apply the absolute value to reproduce the magnitude plots.

[Back to the 20k comparison](../../README.md)
