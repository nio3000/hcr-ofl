| Method / Object | Client message | Scalars formula | Example scalars at C=9, d=512 | Relative size vs full model | Server-side training | Main interpretation |
|---|---|---:|---:|---|---|---|
| Param-FedAvg | full model parameters | `|theta|` | full model | 1.0x | yes | Full-model upload and aggregation baseline. |
| BaseOSFL | model-scale parameters and open-set metadata | implementation dependent | N/A | model-scale | yes | Exact message depends on implementation. |
| O2 | counts and class means | `C(1+d)` | 4,617 | much smaller | no | Compact but often insufficient without covariance. |
| O3 | counts, means, diagonal variances | `C(1+2d)` | 9,225 | much smaller | no | Adds diagonal uncertainty with modest growth. |
| O4 | counts, means, shared covariance | `C(1+d)+d^2` | 266,761 | smaller than full model | no | Stable operating point in the reference hierarchy. |
| O5 | counts, means, class-wise covariance | `C(1+d+d^2)` | 2,363,913 | much heavier | no | Richer covariance object but much heavier and not stronger than O4. |
