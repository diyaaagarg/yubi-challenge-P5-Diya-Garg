# Benchmark & Quantitative Validation Results

## System Performance

| Run | Clients | Days | Wall (s) | Acct-Days/s | p50 (ms) | p95 (ms) | p99 (ms) | Peak Mem (MB) | Breaches |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_50x504 | 50 | 504 | 48.50 | 519.5 | 23.92 | 34.96 | 42.74 | 8.94 | 0 |
| scale_10x_500x63 | 500 | 63 | 27.07 | 1163.9 | 9.05 | 12.41 | 13.67 | 82.66 | 0 |

## Statistical Validation (20 Seeds)

| Strategy | Mean Sharpe | 95% Sharpe CI | Mean Max DD |
| :--- | ---: | ---: | ---: |
| Active Multi-Agent | 0.124 | [-0.296, 0.575] | 7.74% |
| Static Buy-and-Hold | 0.116 | [-0.353, 0.607] | 9.09% |
| Equal-Weight Monthly | 0.146 | [-0.346, 0.662] | 8.85% |

- **Paired Sharpe Diff vs Static Buy-and-Hold**: `+0.0085` (95% CI `[-0.0651, +0.0808]`, p=0.3825, significant=False)
- **Paired Sharpe Diff vs Equal-Weight Monthly**: `-0.0219` (95% CI `[-0.1187, +0.0776]`, p=0.6395, significant=False)
