# Base · WqX + f(X) · step 20,000

We used 16 fixed validation sequences, 1024 tokens each (seed 1729). CPU FP32 inference on an unchanged trained checkpoint.

The linear branch is **WqX**. f(X) is measured after its learned output **LayerNorm**. The nonlinear input uses RMSNorm.

X is the attention input after the block input LayerNorm. Its shared affine scale is not the extra identity-only s vector; both are labelled separately in the raw scale data.

Token histograms use L2 norms across embedding features. Sequence plots use Frobenius norms across tokens and features. The common /2 cancels from the requested ratio.

**A larger branch norm does not establish better predictions.** The denominator is the sum of branch norms, not the norm of their sum; alignment and cancellation also matter. Token samples are correlated, so this is descriptive analysis, not a significance test.

| Layer | Mean linear L2 | Mean f(X) L2 | Share median | Share 5–95% | Tokens with linear norm > nonlinear |
|---:|---:|---:|---:|---|---:|
| 1 | 19.538 | 30.684 | 0.383 | 0.332–0.455 | 0.2% |
| 2 | 45.469 | 31.166 | 0.596 | 0.537–0.622 | 98.0% |
| 3 | 58.327 | 33.329 | 0.640 | 0.588–0.664 | 99.9% |
| 4 | 44.960 | 33.117 | 0.575 | 0.553–0.601 | 100.0% |
| 5 | 46.996 | 33.072 | 0.587 | 0.563–0.611 | 100.0% |
| 6 | 52.225 | 28.785 | 0.644 | 0.626–0.664 | 100.0% |
| 7 | 43.241 | 30.688 | 0.585 | 0.552–0.613 | 98.9% |
| 8 | 42.464 | 30.978 | 0.579 | 0.549–0.608 | 98.1% |
| 9 | 45.126 | 30.662 | 0.595 | 0.564–0.628 | 99.0% |
| 10 | 44.587 | 30.647 | 0.594 | 0.563–0.619 | 98.4% |
| 11 | 40.421 | 30.249 | 0.575 | 0.537–0.600 | 97.6% |
| 12 | 40.925 | 29.418 | 0.585 | 0.544–0.612 | 97.4% |

![relative share histograms](relative_share_histograms.png)

![branch norm histograms](branch_norm_histograms.png)

![scale magnitude histograms](scale_magnitude_histograms.png)

![sequence shares](sequence_shares.png)

[Layer summary](layer_summary.csv) · [Sequence norms](sequence_norms.csv) · [Sample offsets and provenance](analysis.json) · [Scale vectors](scale_vectors.npz) · [Token measurements](branch_samples.npz)

The NumPy archive `branch_samples.npz` contains `samples` indexed by sequence, layer, token and metric. The four metrics are linear L2, nonlinear L2, linear share and cosine alignment. The scale archive contains signed vectors. Apply the absolute value to reproduce the magnitude plots.

[Back to the 20k comparison](../../README.md)
