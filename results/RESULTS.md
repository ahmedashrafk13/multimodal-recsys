# Results

_Dataset: `amazon_video_games`. Test window = interactions after the test cutoff; every metric is over the full catalogue (no sampled negatives), with items already in the user's history excluded._

### Model progression (all test users)

| Model | Recall@10 | Recall@20 | NDCG@10 | HR@10 | MRR@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (all-time) | 0.0050 | 0.0071 | 0.0032 | 0.0129 | 0.0059 |
| Popularity (last 30 days) | 0.0265 | 0.0375 | 0.0166 | 0.0564 | 0.0251 |
| iALS (128 factors) | 0.0092 | 0.0149 | 0.0058 | 0.0188 | 0.0089 |
| Two-tower: ID only | 0.0123 | 0.0199 | 0.0074 | 0.0237 | 0.0106 |
| Two-tower: ID + text + image, hard negatives | 0.0142 | 0.0229 | 0.0088 | 0.0269 | 0.0127 |
| SASRec (BCE, original paper) | 0.0133 | 0.0206 | 0.0086 | 0.0281 | 0.0135 |
| SASRec (full softmax CE) | 0.0166 | 0.0262 | 0.0104 | 0.0353 | 0.0162 |
| BERT4Rec | 0.0158 | 0.0260 | 0.0101 | 0.0326 | 0.0161 |
| LightGBM re-ranker (all features) | **0.0324** | **0.0487** | **0.0201** | **0.0639** | **0.0296** |

### Result groups (NDCG@10)

Held-out users never appear in any training data; cold users have at most 2 prior interactions; the cold-item column scores only targets that never occur in training.

| NDCG@10 | All (n=13,218) | Warm users (n=9,089) | Held-out users (n=1,067) | Cold users (≤2 prior) (n=3,062) | Cold-item targets (n=8,772) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (all-time) | 0.0032 | 0.0031 | 0.0028 | 0.0037 | 0.0000 |
| Popularity (last 30 days) | 0.0166 | 0.0169 | 0.0171 | **0.0154** | **0.0090** |
| iALS (128 factors) | 0.0058 | 0.0068 | 0.0040 | 0.0035 | 0.0000 |
| Two-tower: ID only | 0.0074 | 0.0092 | 0.0058 | 0.0027 | 0.0000 |
| Two-tower: ID + text + image, hard negatives | 0.0088 | 0.0106 | 0.0083 | 0.0038 | 0.0003 |
| SASRec (BCE, original paper) | 0.0086 | 0.0095 | 0.0055 | 0.0070 | 0.0000 |
| SASRec (full softmax CE) | 0.0104 | 0.0111 | 0.0103 | 0.0084 | 0.0000 |
| BERT4Rec | 0.0101 | 0.0111 | 0.0113 | 0.0069 | 0.0000 |
| LightGBM re-ranker (all features) | **0.0201** | **0.0217** | **0.0200** | 0.0151 | 0.0080 |

### Coverage and diversity (top-10 lists)

Coverage = share of the catalogue shown to anyone; Gini = exposure concentration (1 = everything to one item); head share = fraction of slots taken by the 20% most popular items; novelty = mean self-information; ILD = intra-list text-embedding diversity. A model that wins NDCG by recommending only best-sellers shows up here.

| Model | Coverage | Gini ↓ | Head share ↓ | Novelty | ILD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (all-time) | 0.0007 | 1.000 | 1.000 | 5.63 | 0.758 |
| Popularity (last 30 days) | 0.0006 | 1.000 | 0.800 | 9.06 | 0.744 |
| iALS (128 factors) | 0.0987 | 0.975 | 0.889 | 8.79 | 0.670 |
| Two-tower: ID only | 0.1279 | 0.985 | 0.827 | 8.85 | 0.671 |
| Two-tower: ID + text + image, hard negatives | 0.0762 | 0.992 | 0.875 | 8.41 | 0.662 |
| SASRec (BCE, original paper) | 0.0382 | 0.997 | 0.981 | 7.77 | 0.710 |
| SASRec (full softmax CE) | 0.1051 | 0.987 | 0.897 | 8.75 | 0.670 |
| BERT4Rec | 0.1274 | 0.984 | 0.812 | 9.19 | 0.662 |
| LightGBM re-ranker (all features) | 0.0931 | 0.992 | 0.848 | 9.67 | 0.633 |

### Two-tower retrieval: features and hard vs random negatives

Recall@50 is the number that matters for a retrieval stage (it feeds the re-ranker). Cold-item recall shows whether content features let the tower retrieve items it never saw in training.

| Item tower | Recall@50 | NDCG@10 | Cold-item Recall@50 | Val NDCG@10 | Train min |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID only | 0.0372 | 0.0074 | 0.0000 | 0.0122 | 4.3 |
| text only (no ID) | 0.0349 | 0.0070 | **0.0105** | 0.0098 | 2.5 |
| ID + text | **0.0447** | **0.0100** | 0.0039 | **0.0140** | 3.0 |
| ID + text + image | 0.0428 | 0.0091 | 0.0058 | 0.0130 | 2.7 |
| ID + text + image, hard negatives | 0.0407 | 0.0088 | 0.0051 | 0.0127 | 20.1 |

### Re-ranker on vs off

All three rows rank the same candidate pool (two-tower ∪ SASRec ∪ recent popularity); its recall — the ceiling for any re-ranker — is 0.1500.

| Ordering | NDCG@10 | Recall@20 | MRR@100 |
| --- | ---: | ---: | ---: |
| Candidates ordered by SASRec score | 0.0104 | 0.0262 | 0.0162 |
| LightGBM re-ranker (no multimodal features) | 0.0180 | 0.0470 | 0.0275 |
| LightGBM re-ranker (all features) | **0.0201** | **0.0487** | **0.0296** |

Top LambdaMART features by gain share: `item_days_since_last` 9%, `tt_rank` 9%, `txt_sim` 8%, `user_days_since_last` 8%, `item_age_days` 7%, `img_txt_sim` 7%, `sas_rank` 7%, `log_price` 7%, `log_pop_30d` 6%, `img_sim` 5%.

### Image encoders: CNN vs ViT for product search

Held-out gallery of 2,560 products the heads never trained on; each product's text must retrieve its own image among all of them (and vice versa). Text side is the same MiniLM encoder for every trained row.

| Image encoder | T→I R@1 | T→I R@10 | T→I MRR | I→T R@1 | I→T R@10 | T→I median rank ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CLIP ViT-B/32, zero-shot | **0.694** | **0.916** | **0.774** | **0.727** | **0.936** | **1** |
| CLIP ViT (frozen) + trained heads | 0.375 | 0.764 | 0.510 | 0.375 | 0.758 | 2 |
| ResNet-50 (frozen) + trained heads | 0.154 | 0.435 | 0.245 | 0.149 | 0.435 | 17 |
| ResNet-50 layer4 fine-tuned, contrastive | 0.167 | 0.496 | 0.276 | 0.160 | 0.498 | 11 |

### Exploration: simulated A/B test

13,218 test requests × 20 ranked candidates. Click probabilities come from a simulator grounded in what users actually interacted with after the cutoff; the ranker's top-1 click rate is 0.0549 and an oracle picking the best arm gets 0.0980. Mean ± 95% CI over 5 seeds.

| Policy | Expected CTR | Explore rate | Unique items shown |
| --- | ---: | ---: | ---: |
| greedy (no exploration) | 0.0546 ± 0.0005 | 0.00 | 329 |
| eps-greedy ranker (eps=0.1) | 0.0547 ± 0.0010 | 0.10 | 458 |
| linear eps-greedy (eps=0.1) | 0.0519 ± 0.0013 | 0.93 | 487 |
| LinUCB (alpha=0.1) | 0.0522 ± 0.0015 | 0.85 | 443 |
| LinUCB (alpha=0.5) | 0.0526 ± 0.0011 | 0.79 | 490 |

### Off-policy evaluation

Logs were collected by a softmax logging policy on half the requests; each target policy is scored from those logs only, then compared with its true value from the simulator (relative error in brackets).

| Target policy | True value | IPS | SNIPS | Direct method | Doubly robust | Effective sample size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| greedy (no exploration) | 0.0548 | 0.0528 (3.7%) | 0.0534 (2.5%) | 0.0517 (5.6%) | 0.0533 (2.6%) | 1,854 |
| eps-greedy ranker (eps=0.1) | 0.0543 | 0.0535 (1.5%) | 0.0544 (0.2%) | 0.0516 (5.0%) | 0.0543 (0.0%) | 2,153 |
| LinUCB (alpha=0.1) [frozen] | 0.0530 | 0.0615 (16.1%) | 0.0652 (23.0%) | 0.0524 (1.0%) | 0.0646 (22.0%) | 12 |

### Serving: FAISS (d=64, 2,000 real user queries, CPU)

The scaled rows replicate the real item vectors with noise to show how each index behaves at catalogue sizes the dataset does not reach.

| Index | Items | Build s | p50 ms | p99 ms | Batch q/s | Recall@10 vs exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FLAT | 25,612 | 0.0 | 0.708 | 0.987 | 17,973 | 1.000 |
| HNSW | 25,612 | 1.4 | 0.139 | 0.271 | 41,757 | 0.999 |
| IVF | 25,612 | 0.3 | 0.073 | 0.114 | 109,393 | 0.957 |
| FLAT | 1,000,000 | 0.1 | 22.186 | 30.779 | 541 | 1.000 |
| HNSW | 1,000,000 | 205.1 | 0.749 | 5.727 | 8,153 | 0.968 |
| IVF | 1,000,000 | 2.9 | 2.304 | 4.554 | 1,318 | 0.956 |

End-to-end API latency (in-process through the full ASGI stack, CPU, network excluded):

| Endpoint | Requests | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: |
| /recommend/{user} | 200 | 30.0 | 48.7 | 65.2 |
| /recommend/{user}?explore | 200 | 36.1 | 74.1 | 155.3 |
| /similar/{item} | 200 | 8.5 | 13.7 | 15.9 |
| /search/text | 200 | 143.7 | 258.3 | 307.3 |

`/recommend` p50 by stage: retrieval 3.1 ms, sequential 7.5 ms, features 9.9 ms, rerank 4.7 ms, bandit 0.5 ms.
