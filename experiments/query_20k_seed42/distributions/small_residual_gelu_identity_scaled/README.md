# Small · s ⊙ X (learned) + f(X) · step 20,000

We used 16 fixed validation sequences, 1024 tokens each (seed 1729). CPU FP32 inference on an unchanged trained checkpoint.

The linear branch is **s ⊙ X (learned)**. f(X) is measured after its learned output **LayerNorm**. The nonlinear input uses RMSNorm.

X is the attention input after the block input LayerNorm. Its shared affine scale is not the extra identity-only s vector; both are labelled separately in the raw scale data.

Token histograms use L2 norms across embedding features. Sequence plots use Frobenius norms across tokens and features. The common /2 cancels from the requested ratio.

**A larger branch norm does not establish better predictions.** The denominator is the sum of branch norms, not the norm of their sum; alignment and cancellation also matter. Token samples are correlated, so this is descriptive analysis, not a significance test.

| Layer | Mean linear L2 | Mean f(X) L2 | Share median | Share 5–95% | Tokens with linear norm > nonlinear |
|---:|---:|---:|---:|---|---:|
| 1 | 12.698 | 26.868 | 0.321 | 0.306–0.335 | 0.0% |
| 2 | 30.295 | 31.330 | 0.494 | 0.463–0.514 | 34.6% |
| 3 | 30.782 | 38.068 | 0.446 | 0.429–0.473 | 0.0% |
| 4 | 27.757 | 40.142 | 0.401 | 0.376–0.461 | 0.0% |
| 5 | 23.046 | 39.144 | 0.360 | 0.318–0.444 | 0.0% |
| 6 | 15.605 | 35.185 | 0.305 | 0.286–0.336 | 0.0% |

![relative share histograms](relative_share_histograms.png)

![branch norm histograms](branch_norm_histograms.png)

![scale magnitude histograms](scale_magnitude_histograms.png)

![sequence shares](sequence_shares.png)

[Layer summary](layer_summary.csv) · [Sequence norms](sequence_norms.csv) · [Sample offsets and provenance](analysis.json) · [Scale vectors](scale_vectors.npz) · [Token measurements](branch_samples.npz)

The NumPy archive `branch_samples.npz` contains `samples` indexed by sequence, layer, token and metric. The four metrics are linear L2, nonlinear L2, linear share and cosine alignment. The scale archive contains signed vectors. Apply the absolute value to reproduce the magnitude plots.

[Back to the 20k comparison](../../README.md)
