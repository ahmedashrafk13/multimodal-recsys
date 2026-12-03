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
| LightGBM re-ranker (all features) | **0.0440 ± 0.0028** | **0.0692 ± 0.0027** | **0.0269 ± 0.0014** | **0.0794 ± 0.0039** | **0.0376 ± 0.0013** | 3 |

### Which differences are real?

Paired bootstrap over the test users: mean NDCG@10 of the first model minus the second, with its 95% interval. Each of the 2,000 resamples first draws training seeds with replacement from the 3 available (the same draw for both models when they share seeds) and averages every user's score over them, then resamples the test users, so the interval covers training noise as well as user sampling. Deterministic baselines have a single run. "Seeds" counts the training seeds in which the first model scored higher. A difference counts as significant only when the interval excludes zero.

| Comparison | Δ NDCG@10 | 95% CI | p | Seeds | Significant |
| --- | ---: | ---: | ---: | ---: | --- |
| Full pipeline vs recent popularity | +0.0053 (+24%) | [+0.0027, +0.0077] | <0.001 | 3/3 | yes |
| Full pipeline vs SASRec alone | +0.0153 (+132%) | [+0.0133, +0.0174] | <0.001 | 3/3 | yes |
| Re-ranker vs SASRec order of the same pool | +0.0153 (+132%) | [+0.0133, +0.0174] | <0.001 | 3/3 | yes |
| Multimodal features in the re-ranker | +0.0025 (+10%) | [+0.0009, +0.0044] | <0.001 | 3/3 | yes |
| Co-visitation features in the re-ranker | +0.0007 (+3%) | [-0.0003, +0.0016] | 0.176 | 3/3 | no |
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
| Popularity (last 30 days) | 0.0216 | 0.0216 | 0.0222 | 0.0215 | 0.0157 |
| Two-tower: ID only | 0.0094 | 0.0114 | 0.0094 | 0.0036 | 0.0000 |
| Two-tower: ID + text | 0.0113 | 0.0136 | 0.0102 | 0.0049 | 0.0001 |
| SASRec (BCE, original paper) | 0.0100 | 0.0105 | 0.0117 | 0.0081 | 0.0000 |
| BERT4Rec | 0.0126 | 0.0131 | 0.0151 | 0.0103 | 0.0000 |
| SASRec (full softmax CE) | 0.0116 | 0.0128 | 0.0117 | 0.0080 | 0.0000 |
| LightGBM re-ranker (all features) | **0.0269** | **0.0281** | **0.0262** | **0.0237** | 0.0078 |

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
| LightGBM re-ranker (all features) | 0.0934 | 0.992 | 0.881 | 9.17 | 0.622 |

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
| LightGBM re-ranker (no co-visitation features) | 0.0262 ± 0.0014 | 0.0671 ± 0.0014 | 0.0369 ± 0.0014 |
| LightGBM re-ranker (no multimodal features) | 0.0244 ± 0.0004 | 0.0611 ± 0.0021 | 0.0344 ± 0.0002 |
| LightGBM re-ranker (all features) | **0.0269 ± 0.0014** | **0.0692 ± 0.0027** | **0.0376 ± 0.0013** |

Top LambdaMART features by gain share (seed 0): `log_pop_30d` 18%, `tt_rank` 18%, `sas_rank` 8%, `item_days_since_last` 7%, `user_days_since_last` 7%, `txt_sim` 6%, `log_pop_all` 6%, `img_txt_sim` 5%, `item_age_days` 4%, `avg_rating` 4%.

### Online replay: what the stream is worth

All 40,730 post-cutoff events (393 days) are streamed in time order through the serving system. Before each of 4,000 evenly spaced events, the system's live top-10 for that user is checked for the item they are about to buy. Frozen: the system as trained, with no new data. Streaming: every event updates user histories and item counters as it happens, new products enter the catalogue with their first event, and a nightly batch job re-materialises the feature store and refits co-visitation. Both modes use the same trained models. 43% of the events are on products launched after the cutoff. Cells from fewer than 50 events show their count and are not compared.

| System | Data flow | HR@10 | NDCG@10 | HR@10 existing products | HR@10 new products | HR@10 users with no history |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Popularity (30-day, feature store) | frozen at cutoff | 0.0168 | 0.0095 | 0.0295 | 0.0000 | 0.0072 |
| Full pipeline | frozen at cutoff | 0.0210 | 0.0117 | 0.0370 | 0.0000 | 0.0104 |
| Popularity (30-day, feature store) | streaming + daily batch | 0.0300 | 0.0150 | 0.0212 | 0.0416 | **0.0260** |
| Full pipeline | streaming + daily batch | **0.0568** | **0.0299** | **0.0604** | **0.0520** | 0.0130 |

HR@10 with 95% bootstrap intervals over the 4,000 scored events, and paired tests on the same events (seed-0 models, one replay):

| System | Data flow | HR@10 | 95% CI |
| --- | --- | ---: | ---: |
| Popularity (30-day, feature store) | frozen at cutoff | 0.0168 | [0.0125, 0.0208] |
| Full pipeline | frozen at cutoff | 0.0210 | [0.0168, 0.0255] |
| Popularity (30-day, feature store) | streaming + daily batch | 0.0300 | [0.0248, 0.0352] |
| Full pipeline | streaming + daily batch | 0.0568 | [0.0493, 0.0635] |

| Comparison | Δ HR@10 | 95% CI | p | Significant |
| --- | ---: | ---: | ---: | --- |
| Full pipeline: streaming vs frozen | +0.0358 (+170%) | [+0.0292, +0.0425] | <0.001 | yes |
| Streaming: full pipeline vs popularity | +0.0268 (+89%) | [+0.0185, +0.0350] | <0.001 | yes |
| Frozen: full pipeline vs popularity | +0.0043 (+25%) | [-0.0003, +0.0088] | 0.079 | no |

### Image encoders: CNN vs ViT for product search

Held-out gallery of 2,560 products the heads never trained on; each product's text must retrieve its own image among all of them (and vice versa). Text side is the same MiniLM encoder for every trained row.

| Image encoder | T→I R@1 | T→I R@10 | T→I MRR | I→T R@1 | I→T R@10 | T→I median rank ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CLIP ViT-B/32, zero-shot | **0.694** | **0.916** | **0.774** | **0.727** | **0.936** | **1** |
| CLIP ViT (frozen) + trained heads | 0.375 | 0.764 | 0.510 | 0.375 | 0.758 | 2 |
| ResNet-50 (frozen) + trained heads | 0.154 | 0.435 | 0.245 | 0.149 | 0.435 | 17 |
| ResNet-50 layer4 fine-tuned, contrastive | 0.167 | 0.496 | 0.276 | 0.160 | 0.498 | 11 |

### Exploration: simulated A/B test

10,912 test requests × 20 ranked candidates. Click probabilities come from a simulator grounded in what users actually interacted with after the cutoff; the ranker's top-1 click rate is 0.0563 and an oracle picking the best arm gets 0.1113. Mean ± 95% CI over 5 seeds.

| Policy | Expected CTR | Explore rate | Unique items shown |
| --- | ---: | ---: | ---: |
| greedy (no exploration) | 0.0567 ± 0.0010 | 0.00 | 258 |
| eps-greedy ranker (eps=0.1) | 0.0549 ± 0.0009 | 0.10 | 369 |
| linear eps-greedy (eps=0.1) | 0.0526 ± 0.0013 | 0.92 | 478 |
| LinUCB (alpha=0.1) | 0.0530 ± 0.0022 | 0.85 | 364 |
| LinUCB (alpha=0.5) | 0.0537 ± 0.0009 | 0.88 | 392 |

### Off-policy evaluation

Each target policy is scored from 20 independent draws of logs collected by a softmax logging policy (T=3) on half the requests, and compared with its true value from the simulator. Each cell gives the estimator's bias (its mean over the draws minus the true value, relative to the true value) and, in brackets, the typical error of a single draw (mean absolute relative error). Effective sample size is the mean over draws. Training seed 0 is shown; the other seeds are in `results/amazon_video_games_bandit_s1.json`, `results/amazon_video_games_bandit_s2.json`.

| Target policy | True value | IPS bias (error) | SNIPS bias (error) | Direct method bias (error) | Doubly robust bias (error) | Effective sample size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| greedy (no exploration) | 0.0557 | -1.7% (6.6%) | -1.8% (6.6%) | -2.2% (6.5%) | -1.9% (6.8%) | 1,552 |
| eps-greedy ranker (eps=0.1) | 0.0552 | -2.4% (7.2%) | -2.5% (7.5%) | -2.9% (6.9%) | -2.7% (7.7%) | 1,794 |
| LinUCB (alpha=0.1) [frozen] | 0.0550 | -18.3% (23.5%) | -17.0% (26.4%) | -1.0% (11.2%) | -20.3% (26.8%) | 124 |

How much must the logging policy explore before LinUCB can be judged offline? The same LinUCB policy, evaluated from logs collected at increasing softmax temperature (higher = closer to uniform), with the click rate the logging policy itself earned. Errors are the typical relative error of one draw, averaged over 20 log draws:

| Logging temperature | Logging CTR | Effective sample size | IPS error | SNIPS error | DR error | DM error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0554 | 69 | 46.1% | 40.7% | 47.5% | 9.6% |
| 3 | 0.0530 | 120 | 22.0% | 21.1% | 22.1% | 8.3% |
| 10 | 0.0515 | 283 | 16.0% | 15.4% | 15.7% | 6.8% |
| 30 | 0.0521 | 306 | 20.7% | 20.1% | 20.2% | 7.3% |
| 1000 | 0.0511 | 275 | 21.6% | 20.6% | 20.3% | 9.0% |

### Serving: FAISS (d=64, 2,000 real user queries, CPU)

The scaled rows replicate the real item vectors with noise to show how each index behaves at catalogue sizes the dataset does not reach. Recall counts ties with the exact 10th score as hits.

| Index | Items | Build s | p50 ms | p99 ms | Batch q/s | Recall@10 vs exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FLAT | 25,612 | 0.0 | 0.933 | 7.941 | 7,258 | 1.000 |
| HNSW | 25,612 | 2.0 | 0.259 | 0.867 | 22,549 | 0.999 |
| IVF | 25,612 | 0.4 | 0.094 | 0.251 | 67,171 | 0.956 |
| FLAT | 1,000,000 | 0.2 | 27.156 | 54.617 | 513 | 1.000 |
| HNSW | 1,000,000 | 315.9 | 0.511 | 1.153 | 7,949 | 0.954 |
| IVF | 1,000,000 | 2.2 | 2.143 | 4.102 | 1,215 | 0.983 |

End-to-end API latency (in-process through the full ASGI stack, CPU, network excluded):

| Endpoint | Requests | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: |
| /recommend/{user} | 200 | 32.2 | 41.4 | 46.9 |
| /recommend/{user}?explore | 200 | 30.6 | 36.5 | 39.6 |
| /similar/{item} | 200 | 6.6 | 9.5 | 10.5 |
| /search/text | 200 | 104.7 | 117.0 | 135.8 |

`/recommend` p50 by stage: retrieval 2.9 ms, sequential 8.2 ms, features 8.9 ms, rerank 3.0 ms, bandit 0.4 ms.
