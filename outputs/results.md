# EG-MASR experiment results

## Environment

- python: 3.14.0
- platform: Windows-11-10.0.26300-SP0
- processor: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel
- seed: 42
- numpy: 2.5.5
- pandas: 3.1.1
- sklearn: 1.9.1
- scipy: 1.18.1
- matplotlib: 3.11.2
- torch: 2.15.0+cpu
- transformers: 5.24.1
- nli_model: cross-encoder/nli-deberta-v3-base
- fake_nli: False
- quick_mode: False
- total_runtime_minutes: 84.99

## Dataset

| Split | Claims | SUPPORT | CONTRADICT | NOT_ENOUGH_INFO | Supported (binary) | Unsupported (binary) |
|---|---|---|---|---|---|---|
| Training (fit) | 647 | 266 | 131 | 250 | 266 | 381 |
| Validation | 162 | 66 | 42 | 54 | 66 | 96 |
| Test (evaluation) | 300 | 124 | 64 | 112 | 124 | 176 |

Corpus size: 5183 abstracts

## Retrieval (test claims)

- recall@1: 0.4611
- recall@5: 0.7276
- recall@10: 0.7743
- mrr@10: 0.5885
- ndcg@5: 0.6112
- claims_with_gold_in_top5: 226
- claims_gold_ranked_first: 145
- claims_evaluated: 300

## Verification - Full EG-MASR (NLI + lexical)

- accuracy: 0.7500
- precision_pos: 0.7753
- recall_pos: 0.5565
- f1_pos: 0.6479
- precision_neg: 0.7393
- recall_neg: 0.8864
- f1_neg: 0.8062
- macro_precision: 0.7573
- macro_recall: 0.7214
- macro_f1: 0.7270
- mcc: 0.4774
- tp: 69
- fp: 20
- fn: 55
- tn: 156
- predicted_supported: 89
- n: 300
- macro_f1_ci95: [0.6681, 0.7780]

## Baselines

| Method | accuracy | precision_pos | recall_pos | f1_pos | macro_f1 | macro_f1_ci95 | mcc | predicted_supported |
|---|---|---|---|---|---|---|---|---|
| Random Baseline | 0.4967 | 0.4069 | 0.4758 | 0.4387 | 0.4912 | [0.4309, 0.5458] | -0.0126 | 145 |
| Majority Class (always Supported) | 0.4133 | 0.4133 | 1.0000 | 0.5849 | 0.2925 | [0.2647, 0.3213] | 0.0000 | 300 |
| Retrieval-Only Baseline | 0.6667 | 0.5822 | 0.6855 | 0.6296 | 0.6633 | [0.6099, 0.7139] | 0.3339 | 146 |
| Keyword-Cue Baseline | 0.5400 | 0.4397 | 0.4113 | 0.4250 | 0.5208 | [0.4598, 0.5783] | 0.0424 | 116 |
| Naive Bayes | 0.5533 | 0.3077 | 0.0645 | 0.1067 | 0.4044 | [0.3608, 0.4449] | -0.0661 | 26 |
| Logistic Regression | 0.5467 | 0.3421 | 0.1048 | 0.1605 | 0.4250 | [0.3754, 0.4736] | -0.0551 | 38 |
| Linear SVM | 0.5033 | 0.3563 | 0.2500 | 0.2938 | 0.4554 | [0.3962, 0.5125] | -0.0740 | 87 |
| Proposed EG-MASR | 0.7500 | 0.7753 | 0.5565 | 0.6479 | 0.7270 | [0.6681, 0.7780] | 0.4774 | 89 |

## Ablation

| Method | accuracy | precision_pos | recall_pos | f1_pos | macro_f1 | macro_f1_ci95 | mcc | predicted_supported |
|---|---|---|---|---|---|---|---|---|
| Lexical EG-MASR, original weights (0.4/0.3/0.2/0.1, tau=0.45) | 0.6600 | 0.6196 | 0.4597 | 0.5278 | 0.6311 | [0.5705, 0.6851] | 0.2785 | 92 |
| Retrieval + Overlap | 0.6667 | 0.5822 | 0.6855 | 0.6296 | 0.6633 | [0.6099, 0.7139] | 0.3339 | 146 |
| Retrieval + Overlap + Cues (lexical EG-MASR, tuned) | 0.5900 | 0.5024 | 0.8306 | 0.6261 | 0.5861 | [0.5317, 0.6409] | 0.2658 | 205 |
| NLI only (entail - contradict) | 0.6833 | 0.6408 | 0.5323 | 0.5815 | 0.6634 | [0.6063, 0.7150] | 0.3340 | 103 |
| Full EG-MASR (NLI + lexical) | 0.7500 | 0.7753 | 0.5565 | 0.6479 | 0.7270 | [0.6681, 0.7780] | 0.4774 | 89 |

## Reproducibility

- documents_assessed: 1141
- average_score: 0.0989
- min_score: 0.0000
- max_score: 0.6667
- level Low: 1063
- level Moderate: 78
- level High: 0
- detection rate Dataset Availability: 0.0316
- detection rate Code Availability: 0.0009
- detection rate Hyperparameter Disclosure: 0.0000
- detection rate Baseline Comparison: 0.2515
- detection rate Metric Clarity: 0.1332
- detection rate Statistical Reporting: 0.1762

## Efficiency

- index_build_seconds: 0.9384
- avg_latency_s: 4.4900
- min_latency_s: 2.2556
- max_latency_s: 9.5203
- throughput_qps: 0.2227
- memory_rss_mb: 1419.8047
