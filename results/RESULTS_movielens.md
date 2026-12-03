# Results: movielens

_Dataset: `movielens`. Every metric is over the full catalogue that existed at the test cutoff (no sampled negatives), with items already in the user's history excluded. _

**Protocol.** 262 test users and 33,038 target ratings over a 249-day window after the cutoff. Another 7,062 ratings (18%) are of 6,251 movies first rated after the cutoff. A snapshot taken at the cutoff cannot recommend those, so they are left out of the static evaluation and scored by the online replay below.

### Model progression (all test users)

| Model | Recall@10 | Recall@20 | NDCG@10 | HR@10 | MRR@100 | Seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity (all-time) | 0.0328 | 0.0543 | 0.2613 | 0.5649 | 0.4010 | 1 |
| iALS (128 factors) | 0.0129 | 0.0206 | 0.0821 | 0.3435 | 0.2299 | 1 |
| Co-visitation (item-to-item) | 0.0381 | 0.0617 | 0.2831 | 0.5687 | 0.4193 | 1 |
| Popularity (last 30 days) | 0.0550 | 0.0832 | 0.3274 | 0.6908 | 0.4672 | 1 |
| Two-tower: ID only | 0.0053 | 0.0127 | 0.0676 | 0.2595 | 0.2066 | 1 |
| Two-tower: ID + text | 0.0113 | 0.0200 | 0.0833 | 0.3435 | 0.2340 | 1 |
| SASRec (BCE, original paper) | 0.0254 | 0.0429 | 0.2074 | 0.5267 | 0.3416 | 1 |
| BERT4Rec | 0.0331 | 0.0600 | 0.2745 | 0.5649 | 0.3976 | 1 |
| SASRec (full softmax CE) | 0.0317 | 0.0565 | 0.2685 | 0.5916 | 0.4011 | 1 |
| LightGBM re-ranker (all features) | **0.0568** | **0.0927** | **0.3341** | **0.7061** | **0.4925** | 1 |

### Which differences are real?

Paired bootstrap over the test users: mean NDCG@10 of the first model minus the second, with its 95% interval. "Seeds" counts the training seeds in which the first model scored higher. A difference counts as significant only when the interval excludes zero.

| Comparison | Δ NDCG@10 | 95% CI | p | Seeds | Significant |
| --- | ---: | ---: | ---: | ---: | --- |
| Full pipeline vs recent popularity | +0.0067 (+2%) | [-0.0094, +0.0222] | 0.405 | 1/1 | no |
| Full pipeline vs SASRec alone | +0.0656 (+24%) | [+0.0463, +0.0865] | <0.001 | 1/1 | yes |
| Re-ranker vs SASRec order of the same pool | +0.0656 (+24%) | [+0.0463, +0.0865] | <0.001 | 1/1 | yes |
| Multimodal features in the re-ranker | +0.0146 (+5%) | [+0.0066, +0.0226] | <0.001 | 1/1 | yes |
| Co-visitation features in the re-ranker | +0.0189 (+6%) | [+0.0103, +0.0273] | <0.001 | 1/1 | yes |
| Hard vs random negatives (two-tower, no images) | +0.0025 (+3%) | [-0.0048, +0.0096] | 0.516 | 1/1 | no |
| SASRec vs BERT4Rec | -0.0060 (-2%) | [-0.0214, +0.0097] | 0.461 | 0/1 | no |
| SASRec: full-softmax CE vs original BCE | +0.0611 (+29%) | [+0.0447, +0.0785] | <0.001 | 1/1 | yes |

### Result groups (NDCG@10)

Held-out users never appear in any training data; cold users have at most 2 prior interactions; the cold-item column scores only targets that never occur in training.

| NDCG@10 | All (n=262) | Warm users (n=123) | Held-out users (n=20) | Cold users (≤2 prior) (n=119) | Cold-item targets (n=195) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (all-time) | 0.2613 | 0.0827 | 0.1403 | 0.4662 | 0.0000 |
| iALS (128 factors) | 0.0821 | 0.0735 | 0.1687 | 0.0764 | 0.0000 |
| Co-visitation (item-to-item) | 0.2831 | 0.0574 | 0.1203 | **0.5438** | 0.0150 |
| Popularity (last 30 days) | 0.3274 | 0.1398 | 0.1933 | **0.5438** | 0.0602 |
| Two-tower: ID only | 0.0676 | 0.0549 | 0.0941 | 0.0764 | 0.0000 |
| Two-tower: ID + text | 0.0833 | 0.0775 | 0.1609 | 0.0764 | 0.0031 |
| SASRec (BCE, original paper) | 0.2074 | 0.0597 | 0.1172 | 0.3752 | 0.0000 |
| BERT4Rec | 0.2745 | 0.0628 | 0.1439 | 0.5153 | 0.0000 |
| SASRec (full softmax CE) | 0.2685 | 0.0711 | 0.1928 | 0.4852 | 0.0000 |
| LightGBM re-ranker (all features) | **0.3341** | **0.1665** | **0.2147** | 0.5274 | **0.0769** |

### Coverage and diversity (top-10 lists)

Coverage = share of the catalogue shown to anyone; Gini = exposure concentration (1 = everything to one item); head share = fraction of slots taken by the 20% most popular items; novelty = mean self-information; ILD = intra-list text-embedding diversity. A model that wins NDCG by recommending only best-sellers shows up here.

| Model | Coverage | Gini ↓ | Head share ↓ | Novelty | ILD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (all-time) | 0.0034 | 0.999 | 1.000 | 1.46 | 0.594 |
| iALS (128 factors) | 0.0209 | 0.992 | 0.727 | 6.16 | 0.686 |
| Co-visitation (item-to-item) | 0.0211 | 0.992 | 0.944 | 3.73 | 0.613 |
| Popularity (last 30 days) | 0.0029 | 0.999 | 1.000 | 2.67 | 0.594 |
| Two-tower: ID only | 0.0099 | 0.997 | 0.727 | 6.26 | 0.657 |
| Two-tower: ID + text | 0.0174 | 0.994 | 0.720 | 6.78 | 0.659 |
| SASRec (BCE, original paper) | 0.0029 | 0.999 | 1.000 | 1.88 | 0.629 |
| BERT4Rec | 0.0043 | 0.999 | 0.973 | 2.61 | 0.625 |
| SASRec (full softmax CE) | 0.0040 | 0.999 | 1.000 | 1.87 | 0.616 |
| LightGBM re-ranker (all features) | 0.0039 | 0.999 | 0.998 | 2.89 | 0.616 |

### Two-tower retrieval: features and hard vs random negatives

Recall@50 is the number that matters for a retrieval stage (it feeds the re-ranker). Cold-item recall shows whether content features let the tower retrieve items it never saw in training.

| Item tower | Recall@50 | NDCG@10 | Cold-item Recall@50 | Val NDCG@10 | Train min |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID only | 0.0284 | 0.0676 | 0.0000 | 0.0591 | 1.3 |
| text only (no ID) | **0.0462** | **0.0971** | **0.0318** | 0.0667 | 2.9 |
| ID + text | 0.0446 | 0.0833 | 0.0149 | **0.0684** | 3.5 |
| ID + text, hard negatives | 0.0449 | 0.0858 | 0.0091 | 0.0649 | 28.1 |

### Re-ranker on vs off

Every row ranks the same candidate pool (two-tower ∪ SASRec ∪ co-visitation ∪ recent popularity). Its recall, the ceiling for any re-ranker, is 0.4127.

| Ordering | NDCG@10 | Recall@20 | MRR@100 |
| --- | ---: | ---: | ---: |
| Candidates ordered by SASRec score | 0.2685 | 0.0565 | 0.4011 |
| LightGBM re-ranker (no co-visitation features) | 0.3152 | 0.0908 | 0.4826 |
| LightGBM re-ranker (no multimodal features) | 0.3196 | 0.0875 | 0.4853 |
| LightGBM re-ranker (all features) | **0.3341** | **0.0927** | **0.4925** |

Top LambdaMART features by gain share (seed 0): `item_days_since_last` 22%, `sas_score` 21%, `log_pop_30d` 15%, `avg_rating` 8%, `tt_rank` 5%, `item_age_days` 5%, `sas_rank` 5%, `log_pop_all` 3%, `user_days_since_last` 3%, `same_cat_frac` 3%.

### Online replay: what the stream is worth

All 40,100 post-cutoff events (249 days) are streamed in time order through the serving system. Before each of 4,000 evenly spaced events, the system's live top-10 for that user is checked for the item they are about to rate. Frozen: the system as trained, with no new data. Streaming: every event updates user histories and item counters as it happens, new movies enter the catalogue with their first event, and a nightly batch job re-materialises the feature store and refits co-visitation. Both modes use the same trained models. 18% of the events are on movies first rated after the cutoff. Cells from fewer than 50 events show their count and are not compared.

| System | Data flow | HR@10 | NDCG@10 | HR@10 existing movies | HR@10 new movies | HR@10 users with no history |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (30-day, feature store) | frozen at cutoff | 0.0185 | 0.0079 | 0.0225 | 0.0000 | **0.0258** |
| Full pipeline | frozen at cutoff | 0.0185 | 0.0093 | 0.0225 | 0.0000 | 0.0254 |
| Popularity (30-day, feature store) | streaming + daily batch | 0.0232 | 0.0103 | 0.0258 | **0.0113** | 0.1250 (n=8) |
| Full pipeline | streaming + daily batch | **0.0470** | **0.0224** | **0.0556** | 0.0070 | 0.3750 (n=8) |

HR@10 with 95% bootstrap intervals over the 4,000 scored events, and paired tests on the same events (seed-0 models, one replay):

| System | Data flow | HR@10 | 95% CI |
| --- | --- | ---: | ---: |
| Popularity (30-day, feature store) | frozen at cutoff | 0.0185 | [0.0143, 0.0227] |
| Full pipeline | frozen at cutoff | 0.0185 | [0.0145, 0.0230] |
| Popularity (30-day, feature store) | streaming + daily batch | 0.0232 | [0.0187, 0.0280] |
| Full pipeline | streaming + daily batch | 0.0470 | [0.0405, 0.0537] |

| Comparison | Δ HR@10 | 95% CI | p | Significant |
| --- | ---: | ---: | ---: | --- |
| Full pipeline: streaming vs frozen | +0.0285 (+154%) | [+0.0220, +0.0355] | <0.001 | yes |
| Streaming: full pipeline vs popularity | +0.0238 (+102%) | [+0.0177, +0.0305] | <0.001 | yes |
| Frozen: full pipeline vs popularity | +0.0000 (+0.0%) | [-0.0043, +0.0043] | 1.000 | no |

### Exploration: simulated A/B test

262 test requests × 20 ranked candidates. Click probabilities come from a simulator grounded in what users actually interacted with after the cutoff; the ranker's top-1 click rate is 0.2370 and an oracle picking the best arm gets 0.4297. Mean ± 95% CI over 5 seeds.

| Policy | Expected CTR | Explore rate | Unique items shown |
| --- | ---: | ---: | ---: |
| greedy (no exploration) | 0.2635 ± 0.0365 | 0.00 | 13 |
| eps-greedy ranker (eps=0.1) | 0.2118 ± 0.0222 | 0.12 | 26 |
| linear eps-greedy (eps=0.1) | 0.2130 ± 0.0393 | 0.79 | 49 |
| LinUCB (alpha=0.1) | 0.1989 ± 0.0362 | 0.90 | 35 |
| LinUCB (alpha=0.5) | 0.2061 ± 0.0323 | 0.88 | 40 |

### Off-policy evaluation

Each target policy is scored from 20 independent draws of logs collected by a softmax logging policy (T=3) on half the requests, and compared with its true value from the simulator. Each cell gives the estimator's bias (its mean over the draws minus the true value, relative to the true value) and, in brackets, the typical error of a single draw (mean absolute relative error). Effective sample size is the mean over draws.

| Target policy | True value | IPS bias (error) | SNIPS bias (error) | Direct method bias (error) | Doubly robust bias (error) | Effective sample size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| greedy (no exploration) | 0.2446 | -0.5% (30.2%) | -1.9% (24.2%) | -2.0% (25.6%) | -2.6% (26.5%) | 37 |
| eps-greedy ranker (eps=0.1) | 0.2384 | +0.6% (26.1%) | -1.0% (21.5%) | -0.3% (22.6%) | -1.1% (23.6%) | 43 |
| LinUCB (alpha=0.1) [frozen] | 0.2102 | -1.4% (60.3%) | -14.0% (42.1%) | +28.3% (52.9%) | +10.7% (61.8%) | 10 |

How much must the logging policy explore before LinUCB can be judged offline? The same LinUCB policy, evaluated from logs collected at increasing softmax temperature (higher = closer to uniform), with the click rate the logging policy itself earned. Errors are the typical relative error of one draw, averaged over 20 log draws:

| Logging temperature | Logging CTR | Effective sample size | IPS error | SNIPS error | DR error | DM error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.2389 | 12 | 116.2% | 67.4% | 78.0% | 51.5% |
| 3 | 0.2160 | 10 | 62.9% | 44.9% | 34.3% | 27.5% |
| 10 | 0.1996 | 9 | 59.8% | 52.9% | 55.6% | 41.8% |
| 30 | 0.1935 | 7 | 53.1% | 44.0% | 37.4% | 33.8% |
| 1000 | 0.1870 | 7 | 58.9% | 67.9% | 71.4% | 40.8% |

### Serving: FAISS (d=64, 143 real user queries, CPU)

The scaled rows replicate the real item vectors with noise to show how each index behaves at catalogue sizes the dataset does not reach. Recall counts ties with the exact 10th score as hits.

| Index | Items | Build s | p50 ms | p99 ms | Batch q/s | Recall@10 vs exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FLAT | 38,337 | 0.0 | 1.244 | 2.422 | 2,388 | 1.000 |
| HNSW | 38,337 | 3.9 | 0.249 | 0.488 | 18,016 | 0.999 |
| IVF | 38,337 | 0.5 | 0.115 | 0.525 | 40,135 | 0.989 |
| FLAT | 1,000,000 | 0.1 | 32.780 | 65.884 | 47 | 1.000 |
| HNSW | 1,000,000 | 362.4 | 0.638 | 1.466 | 4,528 | 0.742 |
| IVF | 1,000,000 | 2.5 | 1.866 | 3.640 | 1,133 | 0.954 |

End-to-end API latency (in-process through the full ASGI stack, CPU, network excluded):

| Endpoint | Requests | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: |
| /recommend/{user} | 143 | 44.5 | 53.5 | 58.1 |
| /recommend/{user}?explore | 143 | 47.8 | 73.6 | 85.6 |
| /similar/{item} | 143 | 7.3 | 10.0 | 10.6 |

`/recommend` p50 by stage: retrieval 4.4 ms, sequential 12.2 ms, features 11.9 ms, rerank 8.3 ms, bandit 0.4 ms.
