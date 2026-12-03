# Results

_Dataset: `amazon_video_games`. Every metric is over the full catalogue that existed at the test cutoff (no sampled negatives), with items already in the user's history excluded. Values with ± are mean ± standard deviation over 3 training seeds. _

**Protocol.** 10,912 test users and 23,346 target purchases over a 393-day window after the cutoff. Another 17,384 purchases (43%) are of 1,438 products launched after the cutoff. A snapshot taken at the cutoff cannot recommend those, so they are left out of the static evaluation and scored by the online replay below.

### Model progression (all test users)

| Model | Recall@10 | Recall@20 | NDCG@10 | HR@10 | MRR@100 | Seeds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity (all-time) | 0.0067 | 0.0094 | 0.0042 | 0.0156 | 0.0071 | 1 |
| iALS (128 factors) | 0.0121 ± 0.0004 | 0.0195 ± 0.0003 | 0.0074 ± 0.0003 | 0.0236 ± 0.0007 | 0.0108 ± 0.0005 | 3 |
| Co-visitation (item-to-item) | 0.0250 | 0.0394 | 0.0152 | 0.0495 | 0.0227 | 1 |
| Popularity (last 30 days) | 0.0355 | 0.0503 | 0.0216 | 0.0684 | 0.0304 | 1 |
| Two-tower: ID only | 0.0157 ± 0.0014 | 0.0257 ± 0.0010 | 0.0094 ± 0.0007 | 0.0275 ± 0.0019 | 0.0130 ± 0.0007 | 3 |
| Two-tower: ID + text | 0.0190 ± 0.0018 | 0.0313 ± 0.0014 | 0.0113 ± 0.0011 | 0.0339 ± 0.0023 | 0.0159 ± 0.0011 | 3 |
| SASRec (BCE, original paper) | 0.0163 ± 0.0012 | 0.0254 ± 0.0011 | 0.0100 ± 0.0008 | 0.0323 ± 0.0024 | 0.0146 ± 0.0009 | 3 |
| BERT4Rec | 0.0200 ± 0.0005 | 0.0324 ± 0.0017 | 0.0126 ± 0.0003 | 0.0404 ± 0.0010 | 0.0189 ± 0.0006 | 3 |
| SASRec (full softmax CE) | 0.0191 ± 0.0003 | 0.0302 ± 0.0007 | 0.0116 ± 0.0004 | 0.0356 ± 0.0013 | 0.0166 ± 0.0006 | 3 |
| LightGBM re-ranker (all features) | **0.0394 ± 0.0008** | **0.0654 ± 0.0003** | **0.0238 ± 0.0009** | **0.0712 ± 0.0031** | **0.0345 ± 0.0017** | 3 |

### Which differences are real?

Paired bootstrap over the test users: mean NDCG@10 of the first model minus the second, with its 95% interval. Each of the 2,000 resamples first draws training seeds with replacement from the 3 available (the same draw for both models when they share seeds) and averages every user's score over them, then resamples the test users, so the interval covers training noise as well as user sampling. Deterministic baselines have a single run. "Seeds" counts the training seeds in which the first model scored higher. A difference counts as significant only when the interval excludes zero.

| Comparison | Δ NDCG@10 | 95% CI | p | Seeds | Significant |
| --- | ---: | ---: | ---: | ---: | --- |
| Full pipeline vs recent popularity | +0.0022 (+10%) | [-0.0001, +0.0044] | 0.062 | 3/3 | no |
| Full pipeline vs SASRec alone | +0.0122 (+105%) | [+0.0101, +0.0144] | <0.001 | 3/3 | yes |
| Re-ranker vs SASRec order of the same pool | +0.0122 (+105%) | [+0.0101, +0.0144] | <0.001 | 3/3 | yes |
| Multimodal features in the re-ranker | +0.0023 (+11%) | [-0.0001, +0.0048] | 0.054 | 3/3 | no |
| Co-visitation features in the re-ranker | +0.0008 (+3%) | [-0.0010, +0.0028] | 0.379 | 2/3 | no |
| Hard vs random negatives (two-tower) | +0.0001 (+0.5%) | [-0.0008, +0.0009] | 0.896 | 2/3 | no |
| Image features in the two-tower | +0.0003 (+3%) | [-0.0007, +0.0015] | 0.502 | 2/3 | no |
| SASRec vs BERT4Rec | -0.0010 (-8%) | [-0.0022, +0.0002] | 0.099 | 0/3 | no |
| SASRec: full-softmax CE vs original BCE | +0.0016 (+16%) | [+0.0003, +0.0028] | 0.010 | 3/3 | yes |

### Result groups (NDCG@10)

Held-out users never appear in any training data; cold users have at most 2 prior interactions; the cold-item column scores only targets that never occur in training.

| NDCG@10 | All (n=10,912) | Warm users (n=7,527) | Held-out users (n=853) | Cold users (≤2 prior) (n=2,532) | Cold-item targets (n=5,524) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (all-time) | 0.0042 | 0.0041 | 0.0035 | 0.0047 | 0.0000 |
| iALS (128 factors) | 0.0074 | 0.0086 | 0.0051 | 0.0048 | 0.0000 |
| Co-visitation (item-to-item) | 0.0152 | 0.0146 | 0.0150 | 0.0172 | **0.0182** |
| Popularity (last 30 days) | 0.0216 | 0.0216 | 0.0222 | **0.0215** | 0.0157 |
| Two-tower: ID only | 0.0094 | 0.0114 | 0.0094 | 0.0036 | 0.0000 |
| Two-tower: ID + text | 0.0113 | 0.0136 | 0.0102 | 0.0049 | 0.0001 |
| SASRec (BCE, original paper) | 0.0100 | 0.0105 | 0.0117 | 0.0081 | 0.0000 |
| BERT4Rec | 0.0126 | 0.0131 | 0.0151 | 0.0103 | 0.0000 |
| SASRec (full softmax CE) | 0.0116 | 0.0128 | 0.0117 | 0.0080 | 0.0000 |
| LightGBM re-ranker (all features) | **0.0238** | **0.0248** | **0.0239** | 0.0208 | 0.0064 |

### Coverage and diversity (top-10 lists)

Coverage = share of the catalogue shown to anyone; Gini = exposure concentration (1 = everything to one item); head share = fraction of slots taken by the 20% most popular items; novelty = mean self-information; ILD = intra-list text-embedding diversity. A model that wins NDCG by recommending only best-sellers shows up here.

| Model | Coverage | Gini ↓ | Head share ↓ | Novelty | ILD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (all-time) | 0.0007 | 1.000 | 1.000 | 5.63 | 0.758 |
| iALS (128 factors) | 0.0963 | 0.975 | 0.892 | 8.77 | 0.668 |
| Co-visitation (item-to-item) | 0.2820 | 0.931 | 0.583 | 10.86 | 0.723 |
| Popularity (last 30 days) | 0.0006 | 1.000 | 0.800 | 9.06 | 0.744 |
| Two-tower: ID only | 0.1501 | 0.980 | 0.823 | 8.95 | 0.667 |
| Two-tower: ID + text | 0.1363 | 0.982 | 0.837 | 8.99 | 0.647 |
| SASRec (BCE, original paper) | 0.0963 | 0.990 | 0.930 | 8.77 | 0.684 |
| BERT4Rec | 0.1000 | 0.987 | 0.853 | 8.96 | 0.666 |
| SASRec (full softmax CE) | 0.2100 | 0.970 | 0.780 | 9.43 | 0.666 |
| LightGBM re-ranker (all features) | 0.0981 | 0.991 | 0.877 | 9.28 | 0.630 |

### Two-tower retrieval: features and hard vs random negatives

Recall@50 is the number that matters for a retrieval stage (it feeds the re-ranker). Cold-item recall shows whether content features let the tower retrieve items it never saw in training.

| Item tower | Recall@50 | NDCG@10 | Cold-item Recall@50 | Val NDCG@10 | Train min |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID only | 0.0477 ± 0.0026 | 0.0094 ± 0.0007 | 0.0000 ± 0.0000 | 0.0150 | 4.8 |
| text only (no ID) | 0.0437 ± 0.0055 | 0.0091 ± 0.0009 | **0.0178 ± 0.0042** | 0.0116 | 2.0 |
| ID + text | 0.0559 ± 0.0022 | 0.0113 ± 0.0011 | 0.0053 ± 0.0003 | **0.0163** | 3.6 |
| ID + text + image | 0.0566 ± 0.0007 | 0.0117 ± 0.0003 | 0.0063 ± 0.0014 | 0.0158 | 4.0 |
| ID + text + image, hard negatives | **0.0581 ± 0.0015** | **0.0117 ± 0.0003** | 0.0065 ± 0.0008 | 0.0158 | 18.0 |

### Re-ranker on vs off

Every row ranks the same candidate pool (two-tower ∪ SASRec ∪ co-visitation ∪ recent popularity). Its recall, the ceiling for any re-ranker, is 0.3143 ± 0.0018.

| Ordering | NDCG@10 | Recall@20 | MRR@100 |
| --- | ---: | ---: | ---: |
| Candidates ordered by SASRec score | 0.0116 ± 0.0004 | 0.0302 ± 0.0007 | 0.0166 ± 0.0006 |
| LightGBM re-ranker (no co-visitation features) | 0.0230 ± 0.0008 | 0.0612 ± 0.0015 | 0.0328 ± 0.0007 |
| LightGBM re-ranker (no multimodal features) | 0.0215 ± 0.0015 | 0.0567 ± 0.0026 | 0.0308 ± 0.0014 |
| LightGBM re-ranker (all features) | **0.0238 ± 0.0009** | **0.0654 ± 0.0003** | **0.0345 ± 0.0017** |

Top LambdaMART features by gain share (seed 0): `tt_rank` 11%, `user_days_since_last` 8%, `sas_rank` 8%, `img_txt_sim` 7%, `sas_score` 7%, `item_age_days` 7%, `log_pop_30d` 7%, `txt_sim` 6%, `cv_rank` 5%, `item_days_since_last` 5%.

### Online replay: what the stream is worth

All 40,730 post-cutoff events (393 days) are streamed in time order through the serving system. Before each of 4,000 evenly spaced events, the system's live top-10 for that user is checked for the item they are about to buy. Frozen: the system as trained, with no new data. Streaming: every event updates user histories and item counters as it happens, new products enter the catalogue with their first sale, and a nightly batch job re-materialises the feature store and refits co-visitation. Both modes use the same trained models. 43% of the events are on products launched after the cutoff.

| System | Data flow | HR@10 | NDCG@10 | HR@10 existing products | HR@10 new launches | HR@10 users with no history |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (30-day, feature store) | frozen at cutoff | 0.0168 | 0.0095 | 0.0295 | 0.0000 | 0.0072 |
| Full pipeline | frozen at cutoff | 0.0198 | 0.0105 | 0.0348 | 0.0000 | 0.0088 |
| Popularity (30-day, feature store) | streaming + daily batch | 0.0300 | 0.0150 | 0.0212 | 0.0416 | **0.0260** |
| Full pipeline | streaming + daily batch | **0.0515** | **0.0269** | **0.0533** | **0.0491** | 0.0130 |

### Image encoders: CNN vs ViT for product search

Held-out gallery of 2,560 products the heads never trained on; each product's text must retrieve its own image among all of them (and vice versa). Text side is the same MiniLM encoder for every trained row.

| Image encoder | T→I R@1 | T→I R@10 | T→I MRR | I→T R@1 | I→T R@10 | T→I median rank ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CLIP ViT-B/32, zero-shot | **0.694** | **0.916** | **0.774** | **0.727** | **0.936** | **1** |
| CLIP ViT (frozen) + trained heads | 0.375 | 0.764 | 0.510 | 0.375 | 0.758 | 2 |
| ResNet-50 (frozen) + trained heads | 0.154 | 0.435 | 0.245 | 0.149 | 0.435 | 17 |
| ResNet-50 layer4 fine-tuned, contrastive | 0.167 | 0.496 | 0.276 | 0.160 | 0.498 | 11 |

### Exploration: simulated A/B test

10,912 test requests × 20 ranked candidates. Click probabilities come from a simulator grounded in what users actually interacted with after the cutoff; the ranker's top-1 click rate is 0.0548 and an oracle picking the best arm gets 0.1073. Mean ± 95% CI over 5 seeds.

| Policy | Expected CTR | Explore rate | Unique items shown |
| --- | ---: | ---: | ---: |
| greedy (no exploration) | 0.0550 ± 0.0013 | 0.00 | 321 |
| eps-greedy ranker (eps=0.1) | 0.0539 ± 0.0007 | 0.10 | 436 |
| linear eps-greedy (eps=0.1) | 0.0534 ± 0.0008 | 0.85 | 510 |
| LinUCB (alpha=0.1) | 0.0533 ± 0.0013 | 0.90 | 368 |
| LinUCB (alpha=0.5) | 0.0532 ± 0.0014 | 0.80 | 484 |

### Off-policy evaluation

Each target policy is scored from 20 independent draws of logs collected by a softmax logging policy (T=3) on half the requests, and compared with its true value from the simulator. Each cell gives the estimator's bias (its mean over the draws minus the true value, relative to the true value) and, in brackets, the typical error of a single draw (mean absolute relative error). Effective sample size is the mean over draws. Training seed 0 is shown; the other seeds are in `results/amazon_video_games_bandit_s1.json` and `_s2`.

| Target policy | True value | IPS bias (error) | SNIPS bias (error) | Direct method bias (error) | Doubly robust bias (error) | Effective sample size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| greedy (no exploration) | 0.0544 | -2.4% (7.3%) | -2.5% (7.2%) | -2.2% (7.0%) | -2.5% (7.2%) | 1,552 |
| eps-greedy ranker (eps=0.1) | 0.0540 | -3.0% (7.4%) | -3.1% (7.6%) | -2.6% (6.6%) | -3.2% (7.7%) | 1,794 |
| LinUCB (alpha=0.1) [frozen] | 0.0555 | -5.2% (16.6%) | -6.1% (17.9%) | -2.8% (6.9%) | -7.1% (18.3%) | 137 |

How much must the logging policy explore before LinUCB can be judged offline? The same LinUCB policy, evaluated from logs collected at increasing softmax temperature (higher = closer to uniform), with the click rate the logging policy itself earned. Errors are the typical relative error of one draw, averaged over 20 log draws:

| Logging temperature | Logging CTR | Effective sample size | IPS error | SNIPS error | DR error | DM error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0540 | 65 | 72.0% | 70.7% | 80.0% | 12.0% |
| 3 | 0.0521 | 136 | 36.0% | 38.3% | 39.7% | 9.7% |
| 10 | 0.0511 | 342 | 15.5% | 15.3% | 15.1% | 9.1% |
| 30 | 0.0513 | 308 | 22.7% | 23.2% | 22.6% | 11.1% |
| 1000 | 0.0508 | 280 | 23.8% | 23.0% | 23.2% | 11.9% |

### Serving: FAISS (d=64, 2,000 real user queries, CPU)

The scaled rows replicate the real item vectors with noise to show how each index behaves at catalogue sizes the dataset does not reach. Recall counts ties with the exact 10th score as hits.

| Index | Items | Build s | p50 ms | p99 ms | Batch q/s | Recall@10 vs exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FLAT | 25,612 | 0.0 | 0.570 | 0.802 | 17,402 | 1.000 |
| HNSW | 25,612 | 1.4 | 0.135 | 0.226 | 40,554 | 0.999 |
| IVF | 25,612 | 0.3 | 0.064 | 0.086 | 112,104 | 0.956 |
| FLAT | 1,000,000 | 0.1 | 21.120 | 27.690 | 520 | 1.000 |
| HNSW | 1,000,000 | 224.0 | 0.309 | 0.635 | 9,968 | 0.954 |
| IVF | 1,000,000 | 1.6 | 1.277 | 2.196 | 1,293 | 0.983 |

End-to-end API latency (in-process through the full ASGI stack, CPU, network excluded):

| Endpoint | Requests | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: |
| /recommend/{user} | 200 | 30.0 | 37.7 | 42.0 |
| /recommend/{user}?explore | 200 | 27.6 | 32.6 | 33.9 |
| /similar/{item} | 200 | 5.1 | 6.1 | 6.4 |
| /search/text | 200 | 97.4 | 147.3 | 209.8 |

`/recommend` p50 by stage: retrieval 2.6 ms, sequential 7.5 ms, features 8.0 ms, rerank 7.0 ms, bandit 0.4 ms.
