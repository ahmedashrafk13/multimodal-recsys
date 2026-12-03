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
  ┌────────────────────────────▼───────────────────────────────┐
  │ 1  Retrieval   two-tower model → FAISS HNSW, top 150       │  ID + MiniLM text + CLIP image item tower
  │                ∪ SASRec top 100 ∪ co-visitation top 100    │
  │                ∪ 30-day popularity top 200                 │
  ├────────────────────────────────────────────────────────────┤
  │ 2  Sequential  SASRec score and rank for every candidate   │  causal Transformer over the history
  ├────────────────────────────────────────────────────────────┤
  │ 3  Re-rank     LightGBM LambdaMART over 21 features        │  retrieval, sequential, co-visitation, image/text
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
| Baselines | [mmrec/models/baselines.py](mmrec/models/baselines.py) (popularity, iALS), [mmrec/models/covisit.py](mmrec/models/covisit.py) (item-to-item co-visitation) |
| Data and split | [mmrec/data/](mmrec/data/) |
| Experiment runner, results tables, figures | [scripts/run.py](scripts/run.py), [scripts/report.py](scripts/report.py), [scripts/plots.py](scripts/plots.py) |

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

Every trainable model runs with 3 training seeds. Gaps between models are tested with a paired bootstrap over
test users that also resamples the training seeds, so its intervals cover training noise as well.

1. **Model progression:** popularity, then iALS and co-visitation, then the two-tower model, then SASRec and
   BERT4Rec, then the full pipeline with re-ranking.
2. **Image encoders, CNN vs ViT:** text→image and image→text product search on items held out from training.
   ResNet-50 (frozen, and with layer4 fine-tuned contrastively against product text) is compared with CLIP
   ViT-B/32 (zero-shot, and frozen with trained heads). The text side and loss are the same for every
   trained row.
3. **Hard vs random negatives** for two-tower training, plus a feature ablation (ID only, text only,
   ID + text, ID + text + image).
4. **Re-ranker on vs off:** the same candidate pool ordered by SASRec alone, by LambdaMART without
   multimodal features, without co-visitation features, and with all features.
5. **Exploration:** a simulated A/B test of greedy, ε-greedy, linear ε-greedy and LinUCB policies. Off-policy
   estimates (IPS, SNIPS, direct method, doubly robust) are checked against each policy's true value, which
   the simulator knows exactly.
6. **Serving:** FAISS flat, HNSW and IVF build time, latency, throughput and recall at the real catalogue size
   and on a 1M-item scaled catalogue, plus end-to-end API latency per endpoint and per pipeline stage.
7. **Online replay:** every post-cutoff event streamed in time order through the serving system, once frozen
   at the cutoff and once with streaming updates and a nightly batch job, scoring the live top-10 before
   each sampled purchase.

## Key findings

Numbers are from the test window of Amazon Video Games: 10,912 test users and 25,612 products, mean ± standard
deviation over 3 training seeds. Whether a gap is real is checked with a paired bootstrap over test users and
training seeds.
Full tables follow in [Results](#results).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/progression-dark.png">
  <img alt="NDCG@10 by model: full pipeline 0.0238, recent popularity 0.0216, co-visitation 0.0152, BERT4Rec 0.0126, SASRec 0.0116, two-tower 0.0113, iALS 0.0074, all-time popularity 0.0042" src="docs/img/progression-light.png">
</picture>

1. **Recent popularity beats every single learned model, and the full pipeline only edges past it.**
   Recommending whatever sold most in the last 30 days scores NDCG@10 0.0216. BERT4Rec (0.0126), SASRec
   (0.0116), the two-tower model (0.0113) and iALS (0.0074) all fall well short: test-window purchases follow
   trends such as new releases, which models trained on older data cannot see, and a random split would have
   hidden this. The LambdaMART re-ranker reaches 0.0238 ± 0.0009, above recent popularity in all 3 seeds, but
   the 10% gap is borderline: pooled over seeds and users its 95% interval is [−0.0001, +0.0044] (p = 0.06),
   so it is likely real but not established at the 5% level. What is solid is the learning-to-rank step: the
   re-ranker doubles NDCG over SASRec's ordering of the same candidate pool (+105%, p < 0.001, 3 of 3 seeds).
2. **Streaming new events is worth more than any model change.** In the online replay of 393 days after the
   cutoff, the same trained models score HR@10 0.0198 when frozen and 0.0515 when user histories, item
   counters and the feature store keep updating: 2.6× higher. 43% of purchases in that window are of products
   launched after the cutoff, which a frozen system can never recommend (HR@10 0) and the streaming system
   reaches at 0.049. The frozen system decays from 0.041 in the first month to 0.01–0.02; the streaming one
   holds at 0.04–0.07. Streaming popularity is the strongest option only for users with no history at all
   (0.026 vs 0.013). The replay is a single run on seed 0, without confidence intervals.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/replay-dark.png">
  <img alt="HR@10 by month after the cutoff: the streaming pipeline stays between 0.04 and 0.07, the frozen pipeline falls from 0.041 to under 0.02, streaming popularity sits between them" src="docs/img/replay-light.png">
</picture>

3. **It holds for users the models never saw.** On the 853 held-out users the re-ranker scores 0.0239, in line
   with 0.0248 on warm users. Every model encodes a user from their history alone, so no retraining is needed.
4. **Image and text features probably help ranking a little, but it is not established.** Without the four
   multimodal features the re-ranker drops from 0.0238 to 0.0215 on average and loses in all 3 seeds, but
   the per-seed gap ranges from 1% to 18%, and the pooled interval just touches zero (+11%,
   [−0.0001, +0.0048], p = 0.05). In the two-tower model, adding CLIP image features to ID + text changes
   nothing measurable (+3%, p = 0.50).
5. **For product search, CLIP's ViT is far stronger than a ResNet, even a fine-tuned one.** On 2,560 held-out
   products, zero-shot CLIP finds the right image from the text at R@10 0.916 (R@1 0.694). ResNet-50 reaches
   0.435 frozen and 0.496 after contrastively fine-tuning its last block. Fine-tuning helped (+14%) but
   closed little of the gap. CLIP with its own text tower (0.916) also beats CLIP image features paired with
   trained heads on the MiniLM text side (0.764). The 22k training products are too few to relearn an
   alignment that CLIP learned from billions of pairs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/encoders-dark.png">
  <img alt="Text-to-image Recall@10: CLIP zero-shot 0.916, CLIP with trained heads 0.764, fine-tuned ResNet-50 0.496, ResNet-50 with trained heads 0.435" src="docs/img/encoders-light.png">
</picture>

6. **Hard negatives did not help, even with false-negative filtering.** Negatives are mined from the model's
   own FAISS neighbours, skipping the 20 nearest, dropping anything in the user's own history and keeping
   half of each batch random. Retrieval recall@50 moves from 0.0566 ± 0.0007 to 0.0581 ± 0.0015, NDCG@10 is
   identical (0.0117, p = 0.90), and training takes 4.5× longer (18 vs 4 minutes).
7. **Only content features reach products the models never trained on.** ID-only models score exactly 0 on
   the 5,524 test targets that never appear in training. The text-only two-tower retrieves them best
   (recall@50 0.0178). Co-visitation (NDCG 0.0182) and recent popularity (0.0157) rank them better than the
   re-ranker (0.0064), which leans on learned scores those items do not have.
8. **Exploration costs clicks in this setting.** In the simulated A/B test no policy beat greedy (CTR
   0.0550 ± 0.0013). LinUCB (α = 0.5) gave up 3% (0.0532) in exchange for showing 51% more distinct products
   (484 vs 321). Exploration pays off when the ranker is systematically wrong about something it can learn
   online. Here it is already close to the best the simulator rewards for the slot it picks.
9. **Off-policy estimates are only as good as the overlap between policies.** Every estimate is repeated over
   20 independent draws of logs, in each of the 3 seeds. For policies close to the logging policy (effective
   sample size about 1,550–1,800), all four estimators are nearly unbiased (−2% to −3%), and a single draw is
   typically off by 7–8%. LinUCB's choices diverge from the logging policy's by an amount that depends on what
   each seed's LinUCB learned, and the effective sample size follows: 137, 224 and 16. At 137–224, a single
   IPS, SNIPS or DR estimate is typically off by 17–22%; at 16, by 64–78%, and even the average over draws is
   biased by 12–30%. The direct method, which does not reweight, stays within 6–7% in the first two cases and
   19% in the third. How much the logging policy explores sets the error: logging that almost always shows the
   ranker's top pick (softmax temperature 1) misses LinUCB by 27–91%, and once it explores enough
   (temperature 10 and up) the error levels off at 15–26%.
10. **HNSW search is what makes retrieval cheap at scale.** At 1M items, HNSW answers in 0.31 ms at the
    median, about 70× faster than exact search (21 ms), with 95.4% recall; the cost is a 224-second index
    build. IVF is 1.3 ms at 98.3% recall and builds in under 2 seconds. End to end, `/recommend` takes 30 ms at
    the median on CPU; feature assembly (8 ms) and SASRec (7.5 ms) are the slowest steps.

**The main limit is still retrieval.** The candidate pool holds 31% of the products users go on to buy (of
those that existed at the cutoff), and the re-ranker can only reorder what the pool contains.

## Results

<!-- RESULTS:START -->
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
.\run_pipeline.ps1 all --seeds 0 1 2   # all stages, 3 training seeds; output also goes to logs\pipeline.log
.\run_pipeline.ps1 rank                # or one stage (seed 0)
python scripts\plots.py                # README figures from the results files
```

The stages are `prepare`, `images`, `content`, `baselines`, `sequential`, `twotower`, `rank`, `bandit`,
`serving` and `replay`. The trainable ones (`baselines` to `bandit`) run once per seed, one whole seed at a
time. You can stop the run at any point and run the same command again: finished stages are skipped, and
neural models resume from their last epoch checkpoint. On a 4 GB GTX 1650, `images` took 6 minutes and
`content` (embeddings and the ResNet fine-tune) 111 minutes, once. Each seed of the trainable stages then
takes about an hour (sequential models 24–28 minutes, two-tower models 28–38, re-ranker 4–9), `serving`
6 minutes and `replay` 33. Each neural model has a time budget (`--max-minutes`, default 40).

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

**Tests:** `.\.venv\Scripts\python -m pytest -q` runs 25 tests (the Kafka one only when `KAFKA_BOOTSTRAP`
points at a broker). They check that the split leaks nothing,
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
- Three training seeds and default hyperparameters, with no tuning sweep. With 3 seeds the bootstrap's
  seed-level resampling is coarse. The online replay, image-encoder study and serving benchmarks are single
  runs.
- One dataset. The MovieLens-25M loader is included but has not been run through the pipeline.
