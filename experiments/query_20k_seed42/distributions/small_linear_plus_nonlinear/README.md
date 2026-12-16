# Small · WqX + f(X) · step 20,000

We used 16 fixed validation sequences, 1024 tokens each (seed 1729). CPU FP32 inference on an unchanged trained checkpoint.

The linear branch is **WqX**. f(X) is measured after its learned output **LayerNorm**. The nonlinear input uses RMSNorm.

X is the attention input after the block input LayerNorm. Its shared affine scale is not the extra identity-only s vector; both are labelled separately in the raw scale data.

Token histograms use L2 norms across embedding features. Sequence plots use Frobenius norms across tokens and features. The common /2 cancels from the requested ratio.

**A larger branch norm does not establish better predictions.** The denominator is the sum of branch norms, not the norm of their sum; alignment and cancellation also matter. Token samples are correlated, so this is descriptive analysis, not a significance test.

| Layer | Mean linear L2 | Mean f(X) L2 | Share median | Share 5–95% | Tokens with linear norm > nonlinear |
|---:|---:|---:|---:|---|---:|
| 1 | 16.891 | 26.408 | 0.389 | 0.326–0.440 | 0.0% |
| 2 | 41.464 | 24.981 | 0.627 | 0.581–0.647 | 100.0% |
| 3 | 44.125 | 29.977 | 0.597 | 0.566–0.619 | 99.9% |
| 4 | 44.975 | 27.555 | 0.620 | 0.599–0.639 | 99.8% |
| 5 | 37.971 | 27.853 | 0.576 | 0.552–0.601 | 99.8% |
| 6 | 32.416 | 26.693 | 0.549 | 0.513–0.579 | 97.8% |

![relative share histograms](relative_share_histograms.png)

![branch norm histograms](branch_norm_histograms.png)

![scale magnitude histograms](scale_magnitude_histograms.png)

![sequence shares](sequence_shares.png)

[Layer summary](layer_summary.csv) · [Sequence norms](sequence_norms.csv) · [Sample offsets and provenance](analysis.json) · [Scale vectors](scale_vectors.npz) · [Token measurements](branch_samples.npz)

The NumPy archive `branch_samples.npz` contains `samples` indexed by sequence, layer, token and metric. The four metrics are linear L2, nonlinear L2, linear share and cosine alignment. The scale archive contains signed vectors. Apply the absolute value to reproduce the magnitude plots.

[Back to the 20k comparison](../../README.md)
