# Base · X (fixed s = 1) + f(X) · step 20,000

We used 16 fixed validation sequences, 1024 tokens each (seed 1729). CPU FP32 inference on an unchanged trained checkpoint.

The linear branch is **X (fixed s = 1)**. f(X) is measured after its learned output **LayerNorm**. The nonlinear input uses RMSNorm.

X is the attention input after the block input LayerNorm. Its shared affine scale is not the extra identity-only s vector; both are labelled separately in the raw scale data.

Token histograms use L2 norms across embedding features. Sequence plots use Frobenius norms across tokens and features. The common /2 cancels from the requested ratio.

**A larger branch norm does not establish better predictions.** The denominator is the sum of branch norms, not the norm of their sum; alignment and cancellation also matter. Token samples are correlated, so this is descriptive analysis, not a significance test.

| Layer | Mean linear L2 | Mean f(X) L2 | Share median | Share 5–95% | Tokens with linear norm > nonlinear |
|---:|---:|---:|---:|---|---:|
| 1 | 11.485 | 34.819 | 0.245 | 0.231–0.273 | 0.0% |
| 2 | 23.705 | 33.977 | 0.410 | 0.402–0.427 | 0.0% |
| 3 | 34.842 | 35.793 | 0.492 | 0.482–0.510 | 17.6% |
| 4 | 29.583 | 44.057 | 0.401 | 0.386–0.419 | 0.0% |
| 5 | 29.312 | 44.816 | 0.393 | 0.371–0.428 | 0.0% |
| 6 | 29.708 | 44.008 | 0.399 | 0.378–0.437 | 0.0% |
| 7 | 30.712 | 41.634 | 0.424 | 0.414–0.436 | 0.0% |
| 8 | 29.273 | 44.557 | 0.390 | 0.368–0.440 | 0.0% |
| 9 | 29.316 | 45.145 | 0.390 | 0.370–0.427 | 0.0% |
| 10 | 29.105 | 43.121 | 0.401 | 0.385–0.427 | 0.0% |
| 11 | 27.241 | 41.050 | 0.399 | 0.387–0.411 | 0.0% |
| 12 | 27.443 | 39.310 | 0.411 | 0.401–0.421 | 0.0% |

![relative share histograms](relative_share_histograms.png)

![branch norm histograms](branch_norm_histograms.png)

![scale magnitude histograms](scale_magnitude_histograms.png)

![sequence shares](sequence_shares.png)

[Layer summary](layer_summary.csv) · [Sequence norms](sequence_norms.csv) · [Sample offsets and provenance](analysis.json) · [Scale vectors](scale_vectors.npz) · [Token measurements](branch_samples.npz)

The NumPy archive `branch_samples.npz` contains `samples` indexed by sequence, layer, token and metric. The four metrics are linear L2, nonlinear L2, linear share and cosine alignment. The scale archive contains signed vectors. Apply the absolute value to reproduce the magnitude plots.

[Back to the 20k comparison](../../README.md)
