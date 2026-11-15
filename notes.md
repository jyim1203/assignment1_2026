# Assignment 1 - experiment notes (tasks 1-6)

Purpose: record what has been tried so we don't re-run dead ends. Update after each experiment.

## Setup

- Venv: `.venv` (Python 3.11), kernel `Python (CSE158 A1)` / `cse158-a1`.
- Notebook: `assignment1.ipynb`. Predictions go to `predictions/task_N_predictions.csv`.
- Baseline outputs (from `baselines.ipynb`) are backed up in `baseline_predictions/`; the repo
  root holds the submission copies of our current predictions.
- Validation seed is `SEED = 67` in the notebook (an earlier draft used 158). All numbers below use 67.

## Data / validation facts

- Task 1 train: 1.86M rows, 30.9k users, 51.0k items, mean rating 4.008 (sd 1.09).
- Task 3 train: 1.43M rows, 38.2k users, 17.2k items, mean rating 3.834 (sd 1.13).
- Test pairs are disjoint from train; every test user and item appears in train.
- Task 3: 94.7% of test timestamps fall inside the user's train time range -> random holdout is valid, not a future-prediction task.
- No duplicate (user, item) rows in either file.
- Validation: random 10% holdout, same rows for every experiment.
- Task 1 val = 186,775 rows, task 3 val = 143,390 rows.

## Results so far (validation RMSE; leaderboard row is MSE)

| Model | Task 1 | Task 3 |
|---|---|---|
| Global mean | 1.0889 | 1.1323 |
| Bias `mu + b_u + b_i` (tuned) | 0.8713 | 0.9569 |
| surprise SVD (best config) | 0.8762 | 0.9593 |
| Residual MF (bias + factorized residual) | 0.8714 | - |
| Bias + item-item kNN (single feature) | 0.8601 | - |
| **Bias + kNN features + distribution -> XGBoost** | **0.8507** | - |
| Bias + XGBoost residual, time-aware | - | **0.9456** |
| Leaderboard baseline (MSE) | 0.7429 | 0.9820 public / 0.9582 private |

Best bias config both tasks: `lam_u=2, lam_i=5`, 4 ALS iterations. A finer grid found
`lam_u=1, lam_i=5` at 0.8710 (task 1), but the difference is below noise.
Best SVD: task 1 = 16 factors / 30 epochs / lr 0.005 / reg 0.05; task 3 = 64 factors / reg 0.10.

## What worked: task 1 item-item kNN (0.8713 -> 0.8601)

Residual MF says there is no low-rank signal left, but the residuals are locally
correlated across items. The winning model:

1. Fit the tuned bias model and subtract its prediction from every training rating.
2. Build a binary user x item matrix; `implicit.nearest_neighbours.all_pairs_knn(B, K=100)`
   keeps the top-100 cosine neighbours per item (B is users x items; the output is item x item).
3. For a query `(u, i)`, estimate the residual as
   `sum_j sim(i,j) * resid(u,j) / (sum_j |sim(i,j)| + lam)`, over the user's rated neighbours.
4. Predict `clip(bias(u,i) + w * estimate, 0, 5)`.

Chosen values: `K=100`, `lam=50`, `w=0.6`. Validation 0.8601 vs 0.8713 for the bias
(0.8598 with the finer `lam_u=1` bias). Confirmed on two other random splits:
0.8715 -> 0.8597 (seed 1234) and 0.8741 -> 0.8638 (seed 999), so the ~0.011 gain is stable.

Ablations: binary cosine similarity beats residual cosine (0.8622), rating-weighted
cosine (0.8610) and activity/IDF weighting (0.8673). User-user kNN alone is weak
(0.8699) and adding it to item-item only moves 0.8598 -> 0.8592, i.e. noise.

## What worked: task 1 feature stack (0.8601 -> 0.8507 RMSE)

The fixed kNN blend left signal on the table. I built a 27-column feature matrix and trained
XGBoost with squared error:

- user/item distribution features: mean, std, log count, fraction of ratings <=1, and the six
  rating-class proportions; leave-one-out for training rows;
- bias prediction;
- kNN residual estimate and support: sum |sim|, number of rated neighbours, max/mean similarity,
  and `bias + 0.6 * estimate`.

Bias and kNN features are cross-fitted over five folds for every training row; validation/test
features use the full fit. Best config: depth 6, 500 trees, lr 0.03, `min_child_weight=200`,
`subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=5`. Validation MSE 0.7236 (RMSE 0.8507),
versus 0.7398 for the fixed blend; seed 1234 confirms it at 0.7242 MSE (RMSE 0.8510). The
largest win is on rare low ratings: true 0/1 rows are 3.4% of validation but carry a large share
of squared error, and the distribution features let the booster predict more of them.

## What worked: task 3 time-aware XGBoost (0.9569 -> 0.9456)

Trees do not help task 1, but they do help task 3 because the timestamp carries information the
static bias model cannot see. The recipe that works:

1. Fit the tuned bias model; compute **cross-fitted** (5-fold) bias predictions for every fit row.
2. Build features from fit history only:
   - static: user/item smoothed mean, counts, std, `user_mean - item_mean`;
   - relative time: `t - user_mean_t`, `t - user_min_t`, `user_max_t - t`, user timestamp std, year;
   - point-in-time user and item history (strictly before / strictly after `t`): count, mean, std,
     mean-after minus mean-before (drift), last rating, days since last rating, fraction of history,
     counts in the last 7 / 30 days;
   - global rating trend: mean of all fit ratings before `t`.
3. Train XGBoost on `rating - oof_bias`; at prediction time add the full-fit bias prediction.
4. Best config: depth 4, 200 trees, lr 0.05, `min_child_weight=200`, `subsample=0.8`,
   `colsample_bytree=0.8`, `reg_lambda=5`. Deeper / longer overfits.
5. Blending the boosted prediction back with the bias model does not help (w=0.9-1.0 are tied).

Ablation: without the time / as-of features the same booster scores ~0.9565, i.e. the gain comes
from the point-in-time features, not from the trees themselves.

### Task 3 feature-stack extension (2026-11-14; integrated)

Ported the Task 1 rating-distribution and item-item kNN features into the Task 3 time-aware
residual model. All training-row features are cross-fitted over five folds; validation features
use the full fit. The booster still predicts `rating - oof_bias`, and the full-fit bias is added
back at prediction time.

Seed-67 ablation:

| Task 3 variant | MSE | RMSE |
|---|---:|---:|
| time features only | 0.8942 | 0.9456 |
| + distribution only | 0.8925 | 0.9447 |
| + kNN only | 0.8840 | 0.9402 |
| + distribution + kNN | **0.8833** | **0.9399** |

The ablation table uses the 200-tree / lr 0.05 booster. The final notebook uses 300 trees / lr
0.04 and scores **0.8831 MSE / 0.9397 RMSE** on the same split.

K/lam sweep on seed 67 (`time + distribution + kNN`, depth 4, 200 trees, lr 0.05):

| K | lam=10 | lam=50 | lam=100 |
|---:|---:|---:|---:|
| 50 | 0.883649 | 0.883874 | 0.883374 |
| 100 | 0.884077 | 0.883345 | 0.883233 |
| 200 | 0.883625 | 0.883776 | 0.883946 |

The surface is flat: every config is within ~0.0008 MSE. Three-seed confirmation of the leading
configs:

| Config | seed 67 | seed 1234 | seed 999 | mean |
|---|---:|---:|---:|---:|
| K=25, lam=50 | 0.882938 | 0.885377 | 0.878525 | **0.882280** |
| K=25, lam=100 | 0.883421 | 0.884463 | 0.878860 | **0.882248** |
| K=50, lam=100 | 0.883374 | 0.885063 | 0.879692 | 0.882710 |
| K=100, lam=100 | 0.883233 | 0.886161 | 0.879916 | 0.883103 |

Conclusions:

- The feature stack improves Task 3 validation MSE by ~1.1-1.2% (0.8942 -> 0.8831 on seed 67,
  0.8963 -> 0.8862 on seed 1234). The kNN block is the main driver; distribution features add a
  small amount.
- `K=25` is the best 3-seed average; `lam=50` and `lam=100` are tied. The notebook uses
  `K=25, lam=100` (nominal best mean); `K=25, lam=50` is statistically identical.
- Static feature-stack booster: depth 4, 300 trees, lr 0.04. The 200-tree / lr 0.05 variant is
  within 0.0002 RMSE.
- This is validation-only. Task 3 test MSE is already much lower than validation (0.7009/0.7776
  on the leaderboard vs ~0.89 validation), so the leaderboard gain may be smaller.
- The static stack was integrated first (0.8831 MSE / 0.9397 RMSE), then extended with time-aware
  kNN. The time-aware version is the final model below.

### Task 3 time-aware kNN (2026-11-14; integrated)

The static kNN uses all of the user's neighbour ratings, regardless of when they happened. Task 3
has timestamps, so I added:

- neighbour residual using only ratings before / after the query timestamp
  (`before_est`, `after_est`, `drift`);
- exponential time-decay weighted kNN at tau = 30 / 90 / 365 days;
- support counts and similarity mass for each block.

Same cross-fitting setup, `K=25`, `lam=100`. The ablation below uses depth 4 / 300 trees / lr
0.04; the final notebook selects depth 5 / 300 trees / lr 0.04 and scores **0.8739 MSE / 0.9348
RMSE** on seed 67. Seed-67 ablation:

| Task 3 feature set | MSE | RMSE |
|---|---:|---:|
| static kNN | 0.8831 | 0.9397 |
| + before / after | 0.8813 | 0.9388 |
| + decay | 0.8750 | 0.9354 |
| + all time-aware blocks | **0.8742** | **0.9350** |

Seed confirmation (static -> all time-aware):

| Seed | static | all time-aware |
|---:|---:|---:|
| 67 | 0.8831 | 0.8742 |
| 1234 | 0.8845 | 0.8753 |
| 999 | 0.8795 | 0.8715 |

Average: ~0.8824 -> 0.8737 MSE, about **1.0% relative MSE** improvement. The decay block is the
main gain; before / after alone adds less. Integrated into the notebook: Task 3 predictions were
regenerated with the full time-aware kNN block. Final validation on seed 67 is **0.8739 MSE /
0.9348 RMSE** (seed 1234: 0.8753 / 0.9356; seed 999: 0.8715 / 0.9335).

### Task 3 follow-up experiments (2026-11-14; did not work)

1. Hard 30/90-day kNN windows added to the time-aware block: 0.874379 MSE / 0.9351 RMSE vs
   0.873852 / 0.9348 for the current block. No gain; the exponential decay features already
   cover the same signal.
2. kNN on the residual of a time+distribution base model (instead of the static bias residual):
   the base model itself scored 0.9459 RMSE, and the residual model was worse at 0.9002 MSE /
   0.9488 RMSE. The simple version is a dead end. A nested variant using the current
   feature-stack OOF predictions as the base is possible but much heavier.

Conclusion: keep time-aware kNN on bias residuals. The next reasonable Task 3 experiment is a
cross-fitted residual SVD/FM feature, or move effort to Task 4.

## Task 2: interaction prediction (validation accuracy)

The key was getting the validation construction right. The real test pairs have a mean item
count of ~205 in **both** columns, which equals the size-biased item mean
(`sum n_i^2 / sum n_i = 208.7`), not the uniform mean (36.5). So the test negative is sampled
**proportional to item popularity**. The original uniform-negative split was far too easy and
made popularity look useful.

Rebuilt `interaction_split` (and `next_item_pairs` for task 5) to sample unseen negatives
proportional to their training count. Sanity check: the baseline BPR (5 factors, 100 epochs)
scores **0.876** on this split, matching the public/private baseline 0.8716/0.8736.

| Model | Validation accuracy |
|---|---|
| Popularity | 0.499 |
| Item-item cosine kNN | 0.794 |
| BPR 5 factors (baseline recipe) | 0.876 |
| BPR 32 factors | 0.918 |
| BPR 128 factors | 0.930 |
| BPR 256 factors, 300 epochs | 0.932 |
| BPR 384 factors, 300 epochs | 0.933 |
| **3-seed ensemble, 384 factors** | **0.935** |

Blends with popularity or item-item similarity hurt monotonically (0.932 -> 0.915 at
`w_ii=0.5`), so the final model is pure BPR. Recipe: `BayesianPersonalizedRanking(factors=384,
iterations=300, learning_rate=0.05, regularization=0.01)`, average the standardised
`score(item1) - score(item2)` over seeds 67/158/999, pick the higher side. Refit on all rows.

ALS is weak (0.896 on the uniform split, already behind BPR). Task 4's test is built the same
way (mean item count ~945 vs size-biased 952), and task 5's too (mean ~655 vs size-biased 576),
so the shared split change applies to both.

## Task 2 dead ends (do not repeat)

- Popularity: 0.499 on the realistic split (was 0.757 on the old uniform split).
- Item-item cosine kNN from the user's history: 0.794.
- ALS (64/128 factors): 0.896 on the uniform split, clearly behind BPR.
- Blending BPR with popularity / item-item: hurts at every weight tried.
- BPR with lower regularization (0.003/0.001) or higher learning rate (0.1): worse.
- BPR factors beyond 384 / epochs beyond 300: flat (0.932-0.933).
- LightGCN (2026-11-15): 2-layer / 64d PyTorch sparse LightGCN, full-graph propagation
  per mini-batch, BPR loss, popularity-weighted unseen negatives. Validation after 12 epochs
  was only 0.763 (best epoch 5), far below BPR 0.933. The graph propagation is the bottleneck on
  CPU: one 32k-pair step took ~1.1-1.4s, so 12 epochs was ~8 minutes and the validation curve had
  already plateaued. Not competitive within the compute budget.
- Propagating the already-trained 384-factor BPR embeddings through the normalized graph without
  training also hurts: layer 1 0.881, layer 2 0.850, layer 3 0.796 vs BPR 0.933. Fine-tuning
  from BPR with two learnable layer weights initialized at 0 did not help either: 0.9333 ->
  0.9326 / 0.9322 / 0.9315 after 1/2/3 epochs. The graph-smoothed representation is not aligned
  with the BPR objective on this dataset.
- Conclusion for Task 2: BPR remains the strongest practical model; do not re-run LightGCN
  without a GPU or a sampled-subgraph implementation. EASE/MultVAE are the remaining plausible
  new model classes, but both are expensive at 51k items.
- MultVAE (2026-11-15, RTX 5070): 600 hidden / 200 latent, tanh, dropout 0.5, multinomial
  likelihood, KL annealed over 10 epochs, batch 512, Adam 1e-3. Training is fast on GPU
  (~1.2s/epoch), but validation peaked at **0.8666** (epoch 60) and declined after 200 epochs.
  Still far below BPR 0.933. The autoencoder family does not match this split's BPR strength.
  GPU setup used for the probe: `torch 2.14.1+cu130`; the repo requirements still pin the CPU
  build `torch==2.15.0`.

## Task 4: interaction prediction with timestamp (validation accuracy)

The baseline is literally "BPR, just ignore the timestamp". The test timestamp is the held-out
interaction time: 94.7% fall inside the user's train range (2.5% before the first interaction,
2.8% after the last). The negatives are popularity-weighted (mean item count ~945 vs
size-biased 952; 95% of pairs have both items unseen). So the timestamp is real signal.

| Model | Validation accuracy |
|---|---|
| Popularity | 0.520 |
| BPR 5 factors (baseline recipe) | 0.811 |
| BPR 384 factors, 300 epochs | 0.8817 |
| BPR + local-popularity blend | 0.893 |
| Time-aware pairwise ranker | 0.9275 |
| **Ranker + 0.2 * BERT4Rec** | **0.9309** |

The baseline BPR scores 0.811 on this split vs the leaderboard 0.8036/0.8007, so the split is
well calibrated.

Features (computed from a history frame, per candidate item at time `t`):

- BPR user-item affinity (384 factors);
- global log count;
- local popularity: +/-45d count, exponential kernel `tau=7d`, normalised +/-30d log-ratio
  (`log1p(local) - log1p(global * window_share)`);
- item age at `t` (`t - first_ts`) and `last_ts - t`;
- gap to the nearest item interaction before / after `t`;
- item mean / std rating;
- bidirectional Markov features from up to five items before and after `t`: backward
  transition count/probability, forward candidate-to-next count/probability, two-sided and
  reverse transition evidence, and candidate out-degree. Interactions after `t` are legitimate
  because the timestamp is a random holdout.
- time-decayed backward/forward transition counts with 30/90/365-day kernels, so items closer
  to `t` contribute more.

Training set: five disjoint 2% folds of `fit4`. For each fold the other 98% is the history;
the fold's interactions are positives, each paired with a popularity-weighted unseen item.
BPR is refit on each history (5 models). The ranker is a logistic regression
(`fit_intercept=False`, `C=2.0`, scale-only standardisation) on positive-minus-negative
feature differences, trained with both orientations. At prediction time the BPR feature is the
average of the five fold models, matching the training distribution. Validation **0.9275**
for the ranker alone; a small BERT4Rec blend raises it to **0.9309**.

Time-local popularity alone: +/-45d 0.7425, exponential `tau=7d` 0.7521, normalised +/-30d
log-ratio 0.7523. Item-item CF with a time kernel: 0.616 (all history) -> 0.740 (`tau=7d`), but
it adds nothing on top of BPR (ablation 0.8941 -> 0.8942). XGBoost on the ranker features is
slightly worse than logistic regression (0.915 vs 0.919 in 2-fold CV).

Task 4 follow-up experiments:

- More negatives per positive (3 / 5): 0.9212 / 0.9213 vs 0.9215 for one negative. No gain.
- Bidirectional Markov context: added forward `candidate -> next` transition count/probability,
  next-five recent sums/max, two-sided (previous + next) evidence, reverse transitions, and
  candidate out-degree. Seed 67: 0.9246 -> 0.9270; seed 1234: 0.9257 -> 0.9275. The gain is
  concentrated in forward transition probability and candidate out-degree; reverse features add
  little. Integrated; combined with time-decay, notebook **0.9275** before BERT (BPR 0.8817).
- Time-decayed transition counts: weighted the previous/forward counts by 30/90/365-day
  exponential kernels. Seed 67: 0.9270 -> 0.9279; seed 1234: 0.9275 -> 0.9279. Truly global
  windowed transition counts (events near `t` across all users) hurt, 0.9265, so only user-gap
  decay was kept.
- BERT4Rec blend: a 2-layer / 128d bidirectional transformer with item, position and
  target-gap embeddings, trained for 50 epochs on random masked windows. BERT alone scored
  0.8736 on seed 67 and 0.8675 on seed 1234. Blending standardized ranker and BERT scores with
  weight 0.2 improved 0.9279 -> 0.9306 (seed 67) and 0.9279 -> 0.9309 (seed 1234); the final
  notebook went 0.9275 -> **0.9309**. Adding BERT as a ranker feature instead hurt badly
  (0.9091), so it is used only as a post-hoc blend. A single BERT model trained on the 98%
  history gave the same blend gain as averaging the five fold BERT models, so the notebook
  trains one validation model on `fit4` and one test model on `TRAIN[4]`.
- Markov transition features: 0.9215 -> 0.9232 on seed 67 and 0.9217 -> 0.9252 on seed 1234.
  Integrated; the final notebook scores **0.9275** before BERT (BPR 0.8817).
- Item-item similarity to the user's recent items hurt on its own; all temporal features together
  scored 0.9216. XGBoost on the ranker features was worse (0.9204).
- Recent-window BPR on each user's last 10 / 20 / 50 interactions (128 factors, 200 epochs):
  seed 67 base+markov 0.9232 -> 0.9248 with N=20 (all three 0.9249); seed 1234 0.9256 ->
  0.9261. The gain is small and inconsistent, so it was not integrated. It also costs five
  extra BPR fits per prediction.

Task 4 gotchas:

- The test negatives are popularity-weighted, so global popularity alone is ~0.52. Do not use
  the old uniform-negative split for task 4.
- The BPR feature at prediction time must come from models trained on the same history size as
  the training features (the five 98% fold models), not a single 100% model, or the standardised
  feature scale shifts.
- The timestamp is not a future cutoff: using the user's interactions after `t` is legitimate
  (the task is a random holdout, not forecasting).

## Task 5: next-item interaction (validation accuracy)

The test is one row per user: the positive is a held-out future interaction (99.3% of test pairs
have both items unseen in the user's history, and only 0.03% match the last training item), and
the negative is popularity-weighted. Validation therefore holds out each user's last interaction
and pairs it with a popularity-weighted unseen item, using the remaining history as the prefix.

| Model | Validation accuracy |
|---|---|
| Popularity | 0.5245 |
| Markov-1 (first-order transitions) | 0.6135 (30.5% coverage) |
| Item-item CF, last item | 0.6165 |
| Item-item CF, last 20 items, decay 0.5 | 0.7368 |
| BPR 5 factors (baseline recipe) | 0.8320 |
| BPR 128 factors, 200 epochs | 0.8760 |
| BPR 384 factors, 300 epochs | 0.8779 |
| BPR 128/200, 3-seed ensemble | 0.8799 |
| Recent-20 BPR 128/200, 3-seed ensemble | 0.8510 |
| SASRec (32 negatives, 3 epochs) | 0.8248 |
| **Full BPR + 0.3 * recent-20 + 2.0 * Markov-1 - 0.15 * popularity + 0.4 * SASRec** | **0.8960** |

The winning blend uses the 3-seed full-history BPR (128 factors, 200 epochs) as the main score,
adds a 3-seed BPR trained only on each user's last 20 interactions (short-term intent), a
first-order Markov term, a small negative item-popularity correction, and a SASRec sequence
score. The Markov weight is large (2.0) but a transition exists for only 30.5% of rows; accuracy
is flat for weights 1.5-3.0, so the exact value is not critical. The popularity term is
standardized log count(item1) minus log count(item2), with weight -0.15; it debiases against the
popularity-weighted negative. SASRec uses the last 50 items, 32 popularity-weighted unseen
negatives, and a blend weight of 0.4. Item-item features add nothing on top of BPR.

Task 5 follow-up experiments:

- Markov variants: conditional probability 0.6135, PMI 0.5470, popularity-subtracted 0.6467,
  conditional ratio 0.6138. The plain conditional probability was best in the blend.
- Recent-window BPR: last 5 / 10 / 20 / 50 alone scored 0.7917 / 0.8294 / 0.8509 / 0.8676;
  recent-20 remained the best blend term.
- More BPR seeds: full BPR improved from 0.8797 (3 seeds) to 0.8804 (5 seeds); the 5-seed blend
  was 0.8854 vs 0.8851 for 3 seeds, so the extra compute is not worth it.
- Popularity correction: after the BPR + Markov blend, subtracting `0.15 * standardized
  log-popularity difference` raised validation from 0.8851 to 0.8879 on the original negative
  sample and to 0.8885 on a second negative sample (seed 1234). Integrated.
- The negative popularity weight is deliberate: the test negative is popularity-weighted, so
  subtracting a small popularity term favors the less-popular positive item.

Sequence-aware follow-up (integrated):

- Item2vec on user sequences: skip-gram embeddings (128d, window 10, 3 epochs), user vector =
  decayed mean of the last 5 item embeddings. Best validation **0.7714** alone; adding it to the
  BPR blend gave **no gain** at any weight. Rejected.
- SASRec: 2 transformer layers, 64d, max length 50, causal self-attention, right-padded
  sequences, next-item BCE with popularity-weighted unseen negatives. Trained on the last five
  targets of each user's history; validation uses the final held-out item.
- SASRec alone / blend validation by negative count: 4 -> 0.7761 / 0.8923; 16 -> 0.8169 /
  0.8956; 32 -> 0.8296 / 0.8970; 64 -> 0.8289 / 0.8973. The 64-negative run is not worth it:
  it took 1,423s to sample negatives versus about 1s for 32, for only +0.0003.
- The 32-negative SASRec blend was **0.8970** in the probe, about +0.0086 over 0.8884. It
  also improved a second negative sample (seed 1234) from 0.8895 to 0.8925 at 4 negatives, so
  the signal is not split-specific.
- Integrated in the notebook with weight 0.4. The fresh notebook run scored SASRec **0.8248**
  and the final blend **0.8960** (probe 0.8296 / 0.8970); stochastic model init accounts for the
  small difference. The gain over the previous 0.8884 is still **+0.0076**.

Dead ends: second-order Markov (0.5208, 4.3% coverage); conditional "use Markov when a transition
exists" (0.8642, worse than BPR because BPR is stronger even on covered rows, 0.9137 vs 0.8731);
recent-20 BPR alone (0.8510); positive popularity weights hurt; item2vec and item-item last-20 on top of the
blend (+0.0003, noise). A single 384/300 BPR blended with the same recent/Markov parts scores
0.8834, below the 128/200 3-seed ensemble, so the ensemble is the better use of compute.

## Task 6: time-delta prediction (validation MAE)

The test is one row per user and asks for the gap from the last training interaction to the next
one. Validation holds out each user's last interaction and predicts the gap from the previous
interaction to it, which is the same one-step-ahead setup. Deltas are extremely heavy-tailed:
all-gap median 1.04M, all-gap mean 5.86M, validation-target median 4.24M, mean 11.83M, std 21.95M.
The boundary gap is much larger than a typical gap, so the all-history per-user median is biased
low.

| Predictor | Validation MAE |
|---|---|
| Global median | 11,068,576 |
| Global mean | 10,474,065 |
| Median of each user's last gap (global constant) | 10,368,258 |
| All-history per-user median (baseline recipe) | 12,052,136 |
| All-history per-user mean | 14,430,251 |
| Per-user last gap | 13,835,649 |
| Shrink last-10 median to global mean, k=20 (no item) | 10,012,494 |
| Shrunk recent-gap + item-before median, weight 0.10 | 9,988,739 |
| **Final: item-timeline features + MAE GBDT** | **7,055,194 (5-fold CV)** |

Final recipe:

1. `base` = mean of all consecutive gaps in the history.
2. `user_stat` = median of the user's last up to 10 gaps.
3. `n` = number of gaps; shrink `(n * user_stat + 20 * base) / (n + 20)`. Low-activity users
   borrow strength from the global mean; users with long histories keep their own recent median.
4. `item_stat` = median gap before interactions with the target item (population-level timing;
   the test item is new to the user). Fall back to the median of users' last gaps. Add
   `0.10 * (item_stat - base)`.
5. Clip the final prediction at 0; a time delta cannot be negative. This changed validation
   MAE from 9,988,990 to 9,988,739 and removed 104 negative validation predictions.

Dead ends / notes:

- Shrinking toward the global median (best k=10) gave 10.32M; the global mean is a better base.
- User mean, last gap, and higher per-user quantiles are all worse than the recent median.
- Time-window medians (1/2/5 years) and item "after" gaps gave no material gain.
- A 0.4 quantile of the last 10 gaps scored 9,976,239 (only 0.13% better); the median was kept
  for robustness because the test target may be shifted upward.
- An oracle linear fit on raw user features was worse (12.06M): the global constant dominates.
- Metric check: per-user median validation RMSE is 28.24M and global-mean RMSE is 22.75M, both
  above the baseline value 13.56M, so the leaderboard number is almost certainly MAE, not RMSE.

## What worked: task 6 item-timeline GBDT (9,988,739 -> 7,055,194)

The item timeline is the missing signal. For each target item, relative to the user's last
known timestamp `t_last`:

- fraction of item interactions after `t_last`;
- counts in 30/90/365-day windows after `t_last`;
- item age, first/last/median event offsets;
- quantiles / mean / max of item-event gaps after `t_last`;
- item activity before `t_last`, mean item gap.

User gap/activity features: median/mean of last 1/3/10 gaps, all-gap stats, history span,
time to end of known history, 30/90-day activity. The existing shrunk recent-gap prediction is
also a feature.

Target = `log1p(delta)`, XGBoost `reg:absoluteerror`, 5-fold CV. Best config: depth 5, 700 trees,
lr 0.02. CV MAE 7,055,194 (KFold seeds 67/1234/999: 7.055M / 7.061M / 7.059M). Dropping all
item-timeline features raises CV MAE to 9,349,574, so the gain is item timing. Validation item
timelines use `hist6` only; test uses `TRAIN[6]`.

Dead ends:
- End-of-data bound `T_end - t_last`: median 34.3B vs target median 4.24M; never binds.
- First item event after `t_last`: correlation 0.061, weak.
- Oracle constant validation median: 10,356,851 MAE; the current model already beats it.

## Tried and did NOT work (do not repeat)

- **surprise SVD does not beat the tuned bias model.** All configs land at 0.876-0.878 (task 1) and
  0.959-0.962 (task 3). The factors add nothing beyond user/item biases on this data.
- **Longer SVD training makes it worse** (task 1): 100 epochs gave 0.9642 (16f, reg 0.02),
  0.9186 (16f, reg 0.05), 0.9147 (32f), 0.9032 (64f); 200 epochs gave 0.9310. Best is still 30 epochs.
  It is overfitting, not underfitting.
- **More factors does not help**: 32 and 64 factors were flat or slightly worse than 16 at 30 epochs.
- **Higher learning rate hurts**: lr 0.01 gave 0.9319 (32f, 100 epochs) vs 0.9147 at lr 0.005.
- **Lower bias shrinkage is flat**: extending `lam_u` below 2 (0.5, 1, 0) moved RMSE by <= 0.001.
  The optimum is a plateau, not a sharp point.
- **More ALS iterations slightly overfit**: 5 iterations gave 0.8728 / 0.9590 vs 0.8713 / 0.9569 at 4.
  The notebook refits with 4 iterations to stay consistent with selection.
- **XGBoost without kNN/distribution features does not help task 1** (same split, bias = 0.8713):
  - boost the bias residual with static + leave-one-out features: 0.8717;
  - XGBoost on LOO target-encoded features only: 0.9055;
  - raw `user` / `item` IDs as categorical features: 0.9305 (more trees/depth still improving but
    already far behind, and it overfits high-cardinality IDs).
  The additive bias model already captures the signal when the tree only sees static IDs.
  With kNN support features plus rating-distribution features, XGBoost does win: 0.7236 MSE
  (0.8507 RMSE) in Task 1.
- **Residual MF does not beat the bias**: fit biases, then `SVD(biased=False)` on the residuals.
  Best 0.8714 (16 factors, 30 epochs, reg 0.1); lower regularization overfits (0.8790 at reg 0.02),
  more epochs overfit (0.8889 at 60). Blending it with the bias is flat (0.8709 at w=0.2).
- **User-user kNN is weak**: 0.8699 alone; combined with item-item it changes 0.8598 -> 0.8592,
  which is inside noise. Not worth the extra code.
- **Other item-item similarities lose to binary cosine**: residual cosine 0.8622,
  rating-weighted 0.8610, IDF-weighted 0.8673.
- **Blending XGBoost with the bias model on task 3** is flat (0.9456 at w=0.9 and w=1.0).

## Not tried yet (open ideas)

1. Stacking on out-of-fold predictions (ridge or NNLS over bias, residual MF, item-item kNN).
   The kNN model is already additive on top of the bias, so gains here are likely small.
2. Task 3: cross-fitted residual SVD / FM feature. Residual SVD alone did not beat the bias, so
   this is a low-priority feature attempt.
3. Task 3: nested kNN on the residual of the current feature-stack OOF predictions. The simple
   time+distribution base failed, but the full feature-stack base is stronger and untested.
4. Task 3: per-user scaling (`alpha_u`) on top of additive biases, or an ordinal/multiclass
   model over ratings 0-5 with expectation decoding.
5. Significance-weighted item-item similarity (`sim * n_ij / (n_ij + beta)`) instead of plain
   cosine; worth one test if task 1 is revisited.
6. FM: the best first use is a field-aware FM ranker for Task 4 with user, item, time-bucket,
   popularity and activity fields. For Task 3, only consider FM as a cross-fitted extra feature
   after the current kNN stack plateaus.

## Metric ambiguity

The baseline code prints MSE (`sse / n`) under the label "Error". The leaderboard value 0.7429 for
task 1 is consistent with MSE (RMSE ~0.862); read as RMSE it would imply a model far stronger than
anything tried so far. Until confirmed, report both MSE and RMSE.

- Task 3 beats the baseline under either reading.
- Task 1 is behind the leaderboard baseline by 0.016 MSE (~0.009 RMSE) if MSE, but better than the
  runnable baseline's own 0.7862 MSE on its internal split.
- Task 6 baseline 13,563,799 is far below the validation RMSEs (28.24M for the per-user median,
  22.75M for the global mean), so task 6 is MAE, not RMSE.

## Gotchas

- `surprise` accepts the raw string user/item IDs; `implicit` needs them remapped to contiguous
  integer indices (0..n-1), which matters for tasks 2/4/5.
- When building item pairs, never share one numpy array between `item1` and `which`: a `.loc` swap
  silently rewrites the labels. Build separate arrays.
- Notebook is ASCII-only on purpose (previous encoding round-trip corrupted em dashes).
- XGBoost 3.2: `predict(base_margin=...)` is ignored by the sklearn wrapper. Train on residuals and
  add the margin manually (`margin + model.predict(X)`), or the predictions collapse to ~0.
- For as-of features use strict bounds (`searchsorted(..., side="left")` for "before",
  `side="right"` for "after") so a row's own rating is never in its own feature. This also makes the
  same code correct for both training and held-out rows, with no leakage.
