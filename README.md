# Multimodal Product Search and Sequential Recommendation with Bandit Re-Ranking

A recommendation and search system built as the stages production systems use: neural retrieval, sequential
ranking, learning-to-rank and bandit exploration. Product images are encoded both by a CNN and by a Vision
Transformer, and the two are compared under the same metrics. Everything is evaluated on a time-ordered,
user-held-out split, against classical baselines run under the identical protocol.

Most recommender projects stop at matrix factorisation on a random split. A random split leaks the future:
the model trains on interactions that happen after the ones it is asked to predict. This project splits by
time and by user, keeps every feature point-in-time correct, and reports cold-start users and cold-start
items as their own result groups.

## Demo

The FastAPI service ships a demo page at `/`. These screenshots come from the trained models, served locally on
CPU ([how to run it](#running-it)).

**Search by photo.** The query is a cropped, rotated and recompressed copy of a catalogue photo of an arcade
stick, standing in for a phone snapshot. Both encoders put the original product first. After that, CLIP
returns other black controllers. The fine-tuned ResNet-50 returns fighting-game controllers and an arcade
stick, but also two weaker matches (a Stream Deck and Atari paddles).

<img alt="Photo search: an arcade stick photo returns the same arcade stick first from both CLIP and ResNet-50, followed by similar controllers" src="docs/img/demo-photo.webp" width="820">

**Search by description:** "steering wheel for racing games". Every result from both encoders is a racing
wheel. CLIP's scores are cosine similarities between its own text and image towers, so they are not on the
same scale as the ResNet heads' scores.

<img alt="Text search for a racing steering wheel: both encoders return only racing wheels" src="docs/img/demo-text.webp" width="820">

**Recommendations** for user 42, whose 14 earlier purchases are mostly controllers, cases and chargers,
ending with Nintendo Switch accessories. The full four-stage pipeline answers in about 33 ms on a warm server,
with per-stage timings shown above the results.

<img alt="Recommendations for user 42: Switch controllers, screen protectors, a carrying case, a charging dock and other accessories" src="docs/img/demo-recommend.webp" width="820">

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
URLs from the McAuley Lab release on Hugging Face. MovieLens-25M is a second, smaller check
([mmrec/data/movielens.py](mmrec/data/movielens.py)); it has no images, so its results are in their own
[section](#second-dataset-movielens-25m).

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
   multimodal features, without co-visitation features, and with all features. LambdaMART's settings are
   chosen first by 3-fold cross-validation over validation-window requests (16 random settings plus the
   defaults); the test window plays no part in the choice.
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
  <img alt="NDCG@10 by model: full pipeline 0.0269, recent popularity 0.0216, co-visitation 0.0152, BERT4Rec 0.0126, SASRec 0.0116, two-tower 0.0113, iALS 0.0074, all-time popularity 0.0042" src="docs/img/progression-light.png">
</picture>

1. **Recent popularity beats every single learned model; only the full pipeline beats it.** Recommending
   whatever sold most in the last 30 days scores NDCG@10 0.0216. BERT4Rec (0.0126), SASRec (0.0116), the
   two-tower model (0.0113) and iALS (0.0074) all fall well short: test-window purchases follow trends such as
   new releases, which models trained on older data cannot see, and a random split would have hidden this.
   The LambdaMART re-ranker reaches 0.0269 ± 0.0014, 24% above recent popularity (95% interval
   [+0.0027, +0.0077], p < 0.001, ahead in all 3 seeds). With LightGBM's default settings it reached only
   0.0238 (+10%, p = 0.06, not established); the cross-validated settings (15 leaves instead of 63, twice
   the learning rate, L2 regularisation) made the difference. The learning-to-rank step itself is the largest single gain: the re-ranker more
   than doubles NDCG over SASRec's ordering of the same candidate pool (+132%, p < 0.001).
2. **Streaming new events is worth more than any model change.** In the online replay of 393 days after the
   cutoff, the same trained models score HR@10 0.0210 [0.0168, 0.0255] when frozen and 0.0568
   [0.0493, 0.0635] when user histories, item counters and the feature store keep updating: 2.7× higher
   (paired test on the same 4,000 events, p < 0.001). 43% of purchases in that window are of products
   launched after the cutoff, which a frozen system can never recommend (HR@10 0) and the streaming system
   reaches at 0.052. Frozen, the pipeline falls from 0.036 in the first two months to 0.012–0.025; streaming,
   it holds at 0.036–0.080. Frozen at the cutoff, the full pipeline is not distinguishable from popularity
   (+25%, p = 0.08); streaming, it beats streaming popularity by 89% (p < 0.001). Intervals are over the
   scored events of one replay with the seed-0 models.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/replay-dark.png">
  <img alt="HR@10 by month after the cutoff: the streaming pipeline stays between 0.036 and 0.080, the frozen pipeline falls from 0.036 to around 0.02, streaming popularity sits between them" src="docs/img/replay-light.png">
</picture>

3. **It holds for users the models never saw.** On the 853 held-out users the re-ranker scores 0.0262, in line
   with 0.0281 on warm users. Every model encodes a user from their history alone, so no retraining is needed.
4. **Image and text features help ranking; images do not help retrieval.** Without its four multimodal
   features (image-history similarity, image-text similarity, text similarity, has-image) the re-ranker drops
   from 0.0269 to 0.0244, losing in all 3 seeds (+10% with them, [+0.0009, +0.0044], p < 0.001). Before
   tuning, the same gap was borderline (p = 0.05). In the two-tower model, adding CLIP image features to
   ID + text changes nothing measurable (+3%, p = 0.50). The co-visitation features add another 3% to the
   re-ranker, which is not established (p = 0.18).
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
   re-ranker (0.0078), which leans on learned scores those items do not have.
8. **Exploration costs clicks in this setting.** In the simulated A/B test no policy beat greedy (CTR
   0.0567 ± 0.0010). LinUCB (α = 0.5) gave up 5% (0.0537) in exchange for showing 52% more distinct products
   (392 vs 258). Exploration pays off when the ranker is systematically wrong about something it can learn
   online. Here it is already close to the best the simulator rewards for the slot it picks.
9. **Off-policy estimates are only as good as the overlap between policies.** Every estimate is repeated over
   20 independent draws of logs, in each of the 3 seeds. For policies close to the logging policy (effective
   sample size about 1,550–1,800), all four estimators are nearly unbiased (−1% to −3%), and a single draw is
   typically off by 7–9%. LinUCB's choices diverge from the logging policy's by an amount that depends on what
   each seed's LinUCB learned, and the effective sample size follows: 124, 39 and 9. A single IPS, SNIPS or DR
   estimate is then typically off by 24–27%, 38–45% and 96–114%, and even the average over 20 draws is
   biased by up to 20%. The direct method, which does not reweight, stays within 11%, 12% and 17%. How much
   the logging policy explores sets the error: logging that almost always shows the ranker's top pick
   (softmax temperature 1) misses LinUCB by 36–106%, and once it explores enough (temperature 10 and up) the
   error levels off at 15–29%.
10. **HNSW search is what makes retrieval cheap at scale.** At 1M items, HNSW answers in 0.51 ms at the
    median, about 50× faster than exact search (27 ms), with 95.4% recall; the cost is a 316-second index
    build. IVF is 2.1 ms at 98.3% recall and builds in about 2 seconds. End to end, `/recommend` takes 32 ms
    at the median on CPU; feature assembly (8.9 ms) and SASRec (8.2 ms) are the slowest steps.

**The main limit is still retrieval.** The candidate pool holds 31% of the products users go on to buy (of
those that existed at the cutoff), and the re-ranker can only reorder what the pool contains.

## Second dataset: MovieLens-25M

To check which findings are specific to Amazon, the same pipeline and split run on MovieLens-25M. Every rating
counts as an interaction, and an item's text is its title and genres. There are no images, so the image
features, the image two-tower rows and the CNN-vs-ViT study do not apply. To fit an overnight run, the
experiment uses a 3% sample of users (4,876 users, 38,337 movies, 649k training ratings), one training seed,
8 tuning settings instead of 16, a 25-minute budget per neural model and a weekly instead of nightly batch job
in the replay. The test window is 249 days and has 262 test users with 33,038 target ratings, so
intervals are wider than on Amazon. Full tables: [results/RESULTS_movielens.md](results/RESULTS_movielens.md).

| Finding | Amazon Video Games | MovieLens-25M (3% of users) |
| --- | --- | --- |
| Full pipeline vs recent popularity, NDCG@10 | +24%, p < 0.001 | +2%, p = 0.41: not established |
| Re-ranker vs SASRec order of the same pool | +132%, p < 0.001 | +24%, p < 0.001 |
| Content features in the re-ranker | +10%, p < 0.001 (image + text) | +5%, p < 0.001 (text only) |
| Co-visitation features in the re-ranker | +3%, p = 0.18 | +6%, p < 0.001 |
| SASRec: full-softmax CE vs original BCE | +16%, p = 0.010 | +29%, p < 0.001 |
| Hard vs random negatives (two-tower) | +0.5%, p = 0.90 | +3%, p = 0.52 |
| Replay HR@10, streaming vs frozen | 0.0568 vs 0.0210, p < 0.001 | 0.0470 vs 0.0185, p < 0.001 |
| Exploration policy that beats greedy | none | none |

What carries over: learning to rank over a multi-source candidate pool is the biggest model-side gain,
content features help the re-ranker, the full-softmax loss beats SASRec's original BCE, hard negatives do
not pay for their cost, and streaming updates more than double online hit rate. What does not: on MovieLens
the full pipeline is level with recent popularity (NDCG@10 0.334 vs 0.327). Popularity is unusually strong
there; even all-time popularity hits a test target in its top 10 for 56% of users. The text-only two-tower is
the best two-tower on MovieLens (NDCG@10 0.097 vs 0.083 for ID + text, one seed, not tested), which fits
titles and genres being informative about films. Off-policy evaluation cannot be judged on this sample: with
262 requests the effective sample sizes are 7–43, and every estimator is typically off by 20–60%.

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

The stages are `prepare`, `images`, `content`, `baselines`, `sequential`, `twotower`, `tune`, `rank`,
`bandit`, `serving` and `replay`. The trainable ones (`baselines`, `sequential`, `twotower`, `rank`, `bandit`)
run once per seed, one whole seed at a time; `tune` runs once, on the seed-0 models, after seed 0's two-tower
stage. You can stop the run at any point and run the same command again: finished stages are skipped, and
neural models resume from their last epoch checkpoint. On a 4 GB GTX 1650, `images` took 6 minutes and
`content` (embeddings and the ResNet fine-tune) 111 minutes, once. Each seed of the trainable stages then
takes about an hour (sequential models 24–28 minutes, two-tower models 28–38, re-ranker 6–7), `tune`
31 minutes, `serving` 8 and `replay` 42. Each neural model has a time budget (`--max-minutes`, default 40).

The MovieLens run (put `ml-25m.zip` from GroupLens in `data/raw/movielens/`) took 1 h 37 min:

```powershell
.\run_pipeline.ps1 all --dataset movielens --ml-user-frac 0.03 --tune-configs 8 --replay-batch-days 7 --max-minutes 25
```

Its tables go to `results/RESULTS_movielens.md`; Amazon's go to `results/RESULTS.md` and the README.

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

**Tests:** `.\.venv\Scripts\python -m pytest -q` runs 26 tests (the Kafka one only when `KAFKA_BOOTSTRAP`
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
- Three training seeds. With 3 seeds the bootstrap's seed-level resampling is coarse. Only the re-ranker is
  tuned (by cross-validation on the validation window); the neural models use one fixed setting each. The
  online replay (bootstrap intervals over its scored events), image-encoder study and serving benchmarks are
  single runs.
- The MovieLens check is smaller than the Amazon study: 3% of users, one training seed and 262 test users, so
  a gap of a few percent there cannot be resolved.
- There is no hosted demo; the screenshots above come from the local server.
