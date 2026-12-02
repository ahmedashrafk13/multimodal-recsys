# Multimodal Product Search and Sequential Recommendation with Bandit Re-Ranking

A recommendation and search system built as the stages production systems use: neural retrieval, sequential
ranking, learning-to-rank and bandit exploration. Product images are encoded both by a CNN and by a Vision
Transformer, and the two are compared under the same metrics. Everything is evaluated on a time-ordered,
user-held-out split, against classical baselines run under the identical protocol.

Most recommender projects stop at matrix factorisation on a random split. A random split leaks the future:
the model trains on interactions that happen after the ones it is asked to predict. This project splits by
time and by user, keeps every feature point-in-time correct, and reports cold-start users and cold-start
items as their own result groups.

## Pipeline

```
                    request: user id + history
                               │
  ┌────────────────────────────▼──────────────────────────────┐
  │ 1  Retrieval   two-tower model → FAISS HNSW, top 150       │  ID + MiniLM text + CLIP image item tower
  │                ∪ SASRec top 100 ∪ 7-day popularity top 50  │
  ├────────────────────────────────────────────────────────────┤
  │ 2  Sequential  SASRec score and rank for every candidate   │  causal Transformer over the history
  ├────────────────────────────────────────────────────────────┤
  │ 3  Re-rank     LightGBM LambdaMART over 19 features        │  retrieval, sequential, image/text
  │                                                            │  similarity, popularity, recency
  ├────────────────────────────────────────────────────────────┤
  │ 4  Explore     LinUCB picks the featured slot among top 20 │  off-policy evaluated (IPS / SNIPS / DM / DR)
  └────────────────────────────┬───────────────────────────────┘
                               ▼
              FastAPI  ◄── Kafka topic `interactions` ◄── replay of post-cutoff events
                 │          (updates the online feature store and user histories)
                 └── image search: CLIP ViT or contrastive ResNet-50 → FAISS
```

## Repository map

| Spec deliverable | Where it lives |
| --- | --- |
| `retrieval/` (two-tower) | [mmrec/models/two_tower.py](mmrec/models/two_tower.py), [mmrec/index.py](mmrec/index.py) (FAISS flat / HNSW / IVF) |
| `encoders/` (CNN and ViT) | [mmrec/content/encoders.py](mmrec/content/encoders.py) (MiniLM, CLIP ViT-B/32, ResNet-50), [mmrec/content/contrastive.py](mmrec/content/contrastive.py) (InfoNCE training, CNN vs ViT study) |
| `sequential/` | [mmrec/models/sequential.py](mmrec/models/sequential.py) (SASRec and BERT4Rec, written from the attention block up) |
| `ranking/` | [mmrec/rank/reranker.py](mmrec/rank/reranker.py) (multi-source candidates, LambdaMART) |
| `bandit/` | [mmrec/bandit/bandits.py](mmrec/bandit/bandits.py) (LinUCB, linear ε-greedy, click simulator, IPS / SNIPS / DM / DR) |
| `evaluation/` | [mmrec/eval/metrics.py](mmrec/eval/metrics.py), [mmrec/eval/evaluate.py](mmrec/eval/evaluate.py) |
| `serving/` | [mmrec/serving/app.py](mmrec/serving/app.py), [mmrec/serving/pipeline.py](mmrec/serving/pipeline.py), demo page in [mmrec/serving/static/](mmrec/serving/static/) |
| Feature store | [mmrec/features/store.py](mmrec/features/store.py) (Feast-style entities, feature views, point-in-time joins, online store), [mmrec/features/definitions.py](mmrec/features/definitions.py) |
| Event stream | [mmrec/stream/bus.py](mmrec/stream/bus.py) (Kafka, or an in-process bus with the same interface), [scripts/replay.py](scripts/replay.py) |
| Baselines | [mmrec/models/baselines.py](mmrec/models/baselines.py) (popularity, iALS) |
| Data and split | [mmrec/data/](mmrec/data/) |
| Experiment runner, results tables | [scripts/run.py](scripts/run.py), [scripts/report.py](scripts/report.py) |

## Data and split discipline

**Dataset:** Amazon Reviews 2023, Video Games, 5-core (about 815k ratings), with product metadata and image
URLs from the McAuley Lab release on Hugging Face. A MovieLens-25M loader is included
([mmrec/data/movielens.py](mmrec/data/movielens.py)), but the experiments run on Amazon because MovieLens has
no product images.

**Split** ([mmrec/data/bundle.py](mmrec/data/bundle.py)):

- Two global time cutoffs at the 90% and 95% interaction-time quantiles. Nothing is split at random.
- 10% of users are held out entirely. None of their interactions trains any model.
- Models train on interactions before the validation cutoff. Validation targets are the new items each
  user interacts with between the two cutoffs; test targets are the new items after the test cutoff.
- Every feature is computed as of the cutoff of the window it predicts. The feature store's point-in-time
  join takes the latest feature row strictly earlier than the event, and a test checks that future events
  never change a past feature value.
- The re-ranker trains on validation-window labels and is scored on the test window, so its training labels
  and its evaluation never overlap in time.
- Results are reported for all users, warm users, held-out users, cold users (two or fewer prior
  interactions) and cold-item targets (items that never occur in training).

**Metrics:** Recall@k, NDCG@k, Hit Rate@k and MRR over the full catalogue, with no sampled-negative shortcuts.
Coverage, exposure Gini, head share, novelty and intra-list diversity sit next to them, so a model that
scores well on NDCG by recommending only best-sellers is visible.

## Experiments

1. **Model progression:** popularity, then iALS, then the two-tower model, then SASRec and BERT4Rec, then the
   full pipeline with re-ranking.
2. **Image encoders, CNN vs ViT:** text→image and image→text product search on items held out from training.
   ResNet-50 (frozen, and with layer4 fine-tuned contrastively against product text) is compared with CLIP
   ViT-B/32 (zero-shot, and frozen with trained heads). The text side and loss are the same for every
   trained row.
3. **Hard vs random negatives** for two-tower training, plus a feature ablation (ID only, text only,
   ID + text, ID + text + image).
4. **Re-ranker on vs off:** the same candidate pool ordered by SASRec alone, by LambdaMART without
   multimodal features, and by LambdaMART with all features.
5. **Exploration:** a simulated A/B test of greedy, ε-greedy, linear ε-greedy and LinUCB policies. Off-policy
   estimates (IPS, SNIPS, direct method, doubly robust) are checked against each policy's true value, which
   the simulator knows exactly.
6. **Serving:** FAISS flat, HNSW and IVF build time, latency, throughput and recall at the real catalogue size
   and on a 1M-item scaled catalogue, plus end-to-end API latency per endpoint and per pipeline stage.

## Key findings

Numbers are from the test window of Amazon Video Games (13,218 test users, 25,612 products). Full tables
follow in [Results](#results).

1. **The full pipeline is the only model that beats recent popularity.** Recommending whatever sold most in
   the last 30 days (NDCG@10 0.0166) beats every single learned model: SASRec 0.0104, BERT4Rec 0.0101, the
   best two-tower 0.0100 and iALS 0.0058. Test-window purchases follow trends such as new releases, which
   models trained on older data cannot see, and a random split would have hidden this. The LambdaMART
   re-ranker combines the learned scores with point-in-time popularity and recency features and reaches
   0.0201: 21% above recent popularity and 93% above SASRec on its own. Its top features by gain are
   recency features (`item_days_since_last`, `user_days_since_last`, `item_age_days`), which fits that
   explanation.
2. **It also holds for users the models never saw.** On the 1,067 held-out users the re-ranker scores 0.0200,
   the same as on warm users. Every model encodes a user from their history alone, so no retraining is needed.
3. **Image and text features help ranking.** Removing the four multimodal features (image similarity, the
   cross-modal image-to-history-titles similarity, text similarity, has-image) drops the re-ranker from
   0.0201 to 0.0180, a loss of about 10%.
4. **For product search, CLIP's ViT is far stronger than a ResNet, even a fine-tuned one.** On 2,560 held-out
   products, zero-shot CLIP finds the right image from the text at R@10 0.916 (R@1 0.694). ResNet-50 reaches
   0.435 frozen and 0.496 after contrastively fine-tuning its last block. Fine-tuning helped (+14%) but
   closed little of the gap. CLIP with its own text tower (0.916) also beats CLIP image features paired with
   trained heads on the MiniLM text side (0.764). The 22k training products are too few to relearn an
   alignment that CLIP learned from billions of pairs.
5. **Hard negatives did not help here.** Mining hard negatives from the model's own FAISS neighbours gave
   slightly lower retrieval recall@50 (0.0407 vs 0.0428 with random negatives) and took 7× longer to train
   (20 vs 2.7 minutes). Without false-negative filtering, the hard negatives on a 25k-item catalogue are
   often products the user would also buy.
6. **Content features are the only way to retrieve new products.** Of the 13,218 test users, 8,772 have at
   least one target product that never appears in training. ID-only models score exactly 0 on those
   products. The text-only two-tower retrieves them best (recall@50 0.0105), and the re-ranker reaches NDCG
   0.0080 on them, close to recent popularity's 0.0090.
7. **Exploration costs clicks in this setting.** In the simulated A/B test no policy beat greedy (CTR 0.0546).
   LinUCB gave up 4% (0.0526) in exchange for showing 49% more distinct products (490 vs 329). Exploration
   pays off when the ranker is systematically wrong about something it can learn online. Here it is already
   close to the best the simulator rewards for the slot it picks.
8. **Off-policy estimates are only as good as the overlap between policies.** For policies close to the
   logging policy, SNIPS and doubly robust land within 0–2.6% of the true value. For LinUCB the effective
   sample size falls to 12, IPS and DR miss by 16–22%, and only the direct method stays accurate (1%).
9. **HNSW search is what makes retrieval cheap at scale.** At 1M items, HNSW answers in 0.75 ms at the
   median, 30× faster than exact search (22 ms), with 96.8% recall. The cost is a 205-second index build.
   End to end, `/recommend` takes 30 ms at the median on CPU, and feature assembly is the slowest step.

**The main limit is retrieval.** The candidate pool holds only 15% of the products users go on to buy, and
the re-ranker can only reorder what the pool contains. Better retrieval would raise every number above.

## Results

<!-- RESULTS:START -->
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
<!-- RESULTS:END -->

## Running it

**Setup** (Python 3.11 or 3.12, NVIDIA GPU optional):

```powershell
python -m venv .venv
.\.venv\Scripts\pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\pip install -r requirements.txt
```

Put `Video_Games.csv` and `meta_Video_Games.jsonl` from `McAuley-Lab/Amazon-Reviews-2023` in `data/raw/amazon/`.

**Train and evaluate everything:**

```powershell
.\run_pipeline.ps1            # all stages; output also goes to logs\pipeline.log
.\run_pipeline.ps1 rank       # or one stage
```

The stages are `prepare`, `images`, `content`, `baselines`, `sequential`, `twotower`, `rank`, `bandit` and
`serving`. You can stop the run at any point and run the same command again: finished stages are skipped,
and neural models resume from their last epoch checkpoint. On a 4 GB GTX 1650 the full run took 3 hours:
6 minutes to download images, 111 minutes for the content stage (embeddings and the ResNet fine-tune),
19 minutes for the sequential models, 33 minutes for the two-tower models and 14 minutes for everything
after that. Each neural model has a time budget (`--max-minutes`, default 40).

**Serve and demo:**

```powershell
.\.venv\Scripts\uvicorn mmrec.serving.app:app --port 8000
# open http://localhost:8000: upload a product photo to see CLIP and ResNet results side by side
.\.venv\Scripts\python scripts\replay.py --api http://localhost:8000 --limit 2000   # stream new events
```

| Endpoint | Purpose |
| --- | --- |
| `GET /recommend/{user}?k=10&explore=false` | Four-stage pipeline, with per-stage timings in the response |
| `GET /similar/{item}` | Item-to-item lookup through the two-tower FAISS index |
| `GET /search/text?q=...&encoder=clip\|cnn` | Text-to-image product search |
| `POST /search/image?encoder=clip\|cnn` | Uploaded photo to visually similar products |
| `POST /events` | Publish an interaction to the stream |
| `GET /stats` | Latency percentiles per endpoint and stream counters |

**Docker** (serving only; the trained artifacts are mounted read-only):

```bash
docker compose up -d --build      # API on :8000 plus a single-node Kafka
python scripts/replay.py --kafka localhost:9094 --limit 5000 --speedup 86400
```

**Tests:** `.\.venv\Scripts\python -m pytest -q` runs 22 tests. They check that the split leaks nothing,
compare the metrics with hand-computed values, verify point-in-time features, check SASRec's causal mask,
confirm training resumes after an interruption, check off-policy estimates against the true value and test
the Sherman–Morrison update. An end-to-end test runs every training stage, the report and the live API
(recommendations, stream ingestion, exploration) on a synthetic dataset.

## Limitations

- The bandit is evaluated in a simulator built from real post-cutoff interactions, not on live traffic. The
  simulator's ground truth is what makes it possible to check the off-policy estimators.
- The feature store is a small in-house implementation that follows Feast's design. It is not Feast itself.
- The Docker and Kafka setup has not been run on the development machine, which has no Docker. Locally the
  same code paths run through the in-process bus.
- API latency is measured in-process through the ASGI stack on CPU, so it excludes network time.
- Ranking metrics come from one training seed and default hyperparameters, with no tuning sweep. Differences
  of a few percent between neural models (for example SASRec vs BERT4Rec) are within what reseeding could
  change. The large gaps (re-ranker vs single models, CLIP vs ResNet) are not.
- One dataset. The MovieLens-25M loader is included but has not been run through the pipeline.
