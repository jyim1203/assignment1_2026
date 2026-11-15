#!/usr/bin/env python
# coding: utf-8

# # CSE 158 - Assignment 1
# 
# | # | Task | Test columns | Predict | Metric |
# |---|------|--------------|---------|--------|
# | 1 | Rating prediction | `user, item` | `rating` | error (RMSE) |
# | 2 | Interaction prediction | `user, item1, item2` | `which` (one of the two items) | accuracy |
# | 3 | Rating prediction + timestamp | `user, item, timestamp` | `rating` | error (RMSE) |
# | 4 | Interaction prediction + timestamp | `user, timestamp, item1, item2` | `which` | accuracy |
# | 5 | Next-item interaction | `user, item1, item2` | `which` | accuracy |
# | 6 | Time-delta prediction | `user, item` | `delta` | error (MAE) |
# 
# **Deliverables** (see PDF): `writeup.txt`, `assignment1.py`, `task_1_predictions.csv` ... `task_6_predictions.csv`.
# The prediction always goes in the **final column**; for `which` you must output the item ID itself.
# 

# ## 0. Environment

# In[1]:


import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

try:
    from IPython.display import display
except ImportError:
    display = print

DATA_DIR = Path(".")          # CSV files live next to this notebook
OUT_DIR = Path("predictions") # our predictions (baseline outputs in ./ are left untouched)
OUT_DIR.mkdir(exist_ok=True)

SEED = 67
random.seed(SEED)
np.random.seed(SEED)

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)

print("pandas", pd.__version__)
print("numpy ", np.__version__)
print("scipy ", scipy.__version__)


# In[2]:


import implicit

print("implicit", implicit.__version__)
print("data dir", DATA_DIR.resolve())


# ## 1. Data
# 
# * Tasks 1 & 2 share `tasks_1_2_train.csv`; tasks 3 & 4 share `tasks_3_4_train.csv`.
# * Tasks 5 and 6 have their own training files.
# * Every training row is `user, item, timestamp, rating` (ratings are integers `0-5`).
# * Timestamps are anonymised integers and can be **negative** - use differences, not absolute values.
# * `tasks_1_2_train.csv` and `tasks_3_4_train.csv` are **shuffled**.
# * `task_5_train.csv` and `task_6_train.csv` are **grouped by user**, one contiguous block per
#   user, with timestamps non-decreasing inside the block - so **row order is the interaction order**
#   (this is the only ordering signal available for task 5).
# * Every test user also appears in the corresponding training file (checked here for completeness).

# In[3]:


TRAIN_FILES = {
    1: "tasks_1_2_train.csv",
    2: "tasks_1_2_train.csv",
    3: "tasks_3_4_train.csv",
    4: "tasks_3_4_train.csv",
    5: "task_5_train.csv",
    6: "task_6_train.csv",
}
TEST_FILES = {t: f"task_{t}_test.csv" for t in range(1, 7)}

_cache = {}


def load(name):
    '''Read a CSV once and cache it (several tasks share one training file).'''
    if name not in _cache:
        t0 = time.time()
        _cache[name] = pd.read_csv(DATA_DIR / name)
        print(f"loaded {name:22s} {str(_cache[name].shape):14s} {time.time() - t0:5.1f}s")
    return _cache[name]


TRAIN = {t: load(f) for t, f in TRAIN_FILES.items()}
TEST = {t: load(TEST_FILES[t]) for t in range(1, 7)}


# In[4]:


def summarize(df, name):
    row = {"file": name, "rows": len(df), "users": df["user"].nunique()}
    row["items"] = df["item"].nunique() if "item" in df.columns else np.nan
    if "rating" in df.columns:
        row["mean_rating"] = round(df["rating"].mean(), 3)
    if "timestamp" in df.columns:
        row["ts_min"] = int(df["timestamp"].min())
        row["ts_max"] = int(df["timestamp"].max())
    return row


display(pd.DataFrame([summarize(TRAIN[t], TRAIN_FILES[t]) for t in (1, 3, 5, 6)]))
display(pd.DataFrame([summarize(TEST[t], TEST_FILES[t]) for t in range(1, 7)]))

for t in (1, 3, 5, 6):
    share = TRAIN[t]["rating"].value_counts(normalize=True).sort_index().round(3)
    print(f"task {t} rating distribution:", dict(share))


# In[5]:


# Sanity checks that matter later
for t in range(1, 7):
    test_users = set(TEST[t]["user"].unique())
    train_users = set(TRAIN[t]["user"].unique())
    print(f"task {t}: {len(test_users - train_users)} test users unseen in train "
          f"(of {len(test_users)}), test rows = {len(TEST[t]):,}")


# ## 2. Shared utilities
# 
# Metrics, plus a writer that appends the prediction as the final column of the test file (so the
# format can never drift) and a strict format checker.
# 

# In[6]:


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


# In[7]:


def write_predictions(task, predictions, out_dir=OUT_DIR):
    '''Write task_{task}_predictions.csv = test file + prediction column.'''
    test_lines = (DATA_DIR / TEST_FILES[task]).read_text().splitlines()
    predictions = list(predictions)
    if len(predictions) != len(test_lines) - 1:
        raise ValueError(f"task {task}: expected {len(test_lines) - 1} predictions, got {len(predictions)}")

    out_path = Path(out_dir) / f"task_{task}_predictions.csv"
    with open(out_path, "w", newline="") as f:
        f.write(test_lines[0] + "\n")
        for line, p in zip(test_lines[1:], predictions):
            f.write(f"{line},{p}\n")
    print(f"wrote {out_path} ({len(predictions):,} rows)")
    return out_path


def check_output(task, out_dir=OUT_DIR):
    '''Verify row count, untouched input columns, non-empty prediction, valid `which`.'''
    test_lines = (DATA_DIR / TEST_FILES[task]).read_text().splitlines()
    pred_lines = (Path(out_dir) / f"task_{task}_predictions.csv").read_text().splitlines()
    assert len(pred_lines) == len(test_lines), f"row count {len(pred_lines)} != {len(test_lines)}"
    assert pred_lines[0] == test_lines[0], "header was modified"

    header = test_lines[0].split(",")
    for i, (tline, pline) in enumerate(zip(test_lines[1:], pred_lines[1:]), start=2):
        assert pline.startswith(tline + ","), f"row {i}: input columns were modified"
        value = pline[len(tline) + 1:].strip()
        assert value and value.lower() != "nan", f"row {i}: empty prediction"
        if task in (2, 4, 5):
            cols = dict(zip(header, tline.split(",")))
            assert value in (cols["item1"], cols["item2"]), f"row {i}: {value!r} is not item1/item2"
    print(f"task {task}: {len(test_lines) - 1:,} rows, format OK")


# ## 3. Validation splits
# 
# The test sets have no labels, so we mimic each test's construction from the training data.
# The item-count distribution of the real test pairs shows how the negatives were drawn: for
# tasks 2, 4 and 5 both `item1` and `item2` have a mean training count close to the
# size-biased item mean (`sum n_i^2 / sum n_i`), i.e. the negative is sampled **proportional
# to item popularity**, not uniformly. A uniform-negative split makes popularity look useful
# and overstates every ranker, so we match the test instead.
# 
# | Task | Validation construction |
# |------|------------------------|
# | 1, 3 | random 10% of rows held out; predict the rating |
# | 2, 4 | 2% of interactions held out as positives, each paired with an unseen item sampled proportional to its training count; pair order randomised |
# | 5 | each user's **last** interaction is the positive target (earlier rows = history), paired with a popularity-weighted unseen item - same shape as the real test (one row per user) |
# | 6 | each user's last interaction is the target; `delta` = gap to the user's previous interaction |
# 
# Sanity check: on the task 2 split the baseline BPR (5 factors) scores **0.876**, matching the
# public/private leaderboard baseline of 0.8716/0.8736. These are proxies, not the real test
# construction - treat the numbers as a development signal.
# 

# In[8]:


def rating_split(df, frac=0.10, seed=SEED):
    rng = np.random.default_rng(seed)
    held = rng.random(len(df)) < frac
    return df.loc[~held].reset_index(drop=True), df.loc[held].reset_index(drop=True)


def _unseen_negatives(df, users, rng):
    """One item per user: popularity-weighted (matching the test) and never seen."""
    counts = df["item"].value_counts()
    items = counts.index.to_numpy()
    probs = counts.to_numpy(dtype=float) / counts.sum()
    seen = df.groupby("user")["item"].apply(set).to_dict()

    neg = np.empty(len(users), dtype=object)
    for k, u in enumerate(users):
        s = seen.get(u, ())
        while True:
            cand = items[rng.choice(len(items), p=probs)]
            if cand not in s:
                neg[k] = cand
                break
    return neg


def interaction_split(df, frac=0.02, seed=SEED):
    '''Hold out interactions as positives, pair each with a popularity-weighted unseen item.'''
    rng = np.random.default_rng(seed)
    held = rng.random(len(df)) < frac
    fit, pos = df.loc[~held].reset_index(drop=True), df.loc[held].reset_index(drop=True)

    users = pos["user"].to_numpy()
    pos_items = pos["item"].to_numpy()
    neg_items = _unseen_negatives(df, users, rng)

    # Randomise which side the positive appears on. Build separate arrays first:
    # sharing one array between item1 and `which` would corrupt the labels.
    item1 = pos_items.copy()
    item2 = np.array(neg_items, dtype=object)
    swap = rng.random(len(item1)) < 0.5
    item1[swap], item2[swap] = item2[swap].copy(), item1[swap].copy()

    out = pd.DataFrame({"user": users, "item1": item1, "item2": item2, "which": pos_items.copy()})
    if "timestamp" in df.columns:
        out.insert(1, "timestamp", pos["timestamp"].to_numpy())
    return fit, out


def last_interaction_split(df):
    '''Split a user-grouped, time-ordered file into (history, last interaction per user).'''
    is_last = ~df["user"].duplicated(keep="last")
    return df.loc[~is_last].reset_index(drop=True), df.loc[is_last].reset_index(drop=True)


def next_item_pairs(history, last, seed=SEED):
    '''Validation pairs matching task 5: last item vs. a popularity-weighted unseen item.'''
    rng = np.random.default_rng(seed)
    users = last["user"].to_numpy()
    pos_items = last["item"].to_numpy()
    neg_items = _unseen_negatives(history, users, rng)

    item1 = pos_items.copy()
    item2 = np.array(neg_items, dtype=object)
    swap = rng.random(len(item1)) < 0.5
    item1[swap], item2[swap] = item2[swap].copy(), item1[swap].copy()

    return pd.DataFrame({"user": users, "item1": item1, "item2": item2, "which": pos_items.copy()})


def delta_examples(history, last):
    '''Validation targets matching task 6: gap from the previous interaction to the last one.'''
    prev_ts = history.groupby("user")["timestamp"].last()
    delta = last["timestamp"].to_numpy() - last["user"].map(prev_ts).to_numpy()
    return pd.DataFrame({"user": last["user"].to_numpy(), "item": last["item"].to_numpy(), "delta": delta})


# In[9]:


# Build all validation splits once; later sections just use them.
fit1, val1 = rating_split(TRAIN[1])
fit2, val2 = interaction_split(TRAIN[2])
fit3, val3 = rating_split(TRAIN[3])
fit4, val4 = interaction_split(TRAIN[4])

hist5, last5 = last_interaction_split(TRAIN[5])
val5 = next_item_pairs(hist5, last5)

hist6, last6 = last_interaction_split(TRAIN[6])
val6 = delta_examples(hist6, last6)

for name, v in [("task 1", val1), ("task 2", val2), ("task 3", val3),
                ("task 4", val4), ("task 5", val5), ("task 6", val6)]:
    print(f"{name} validation rows: {len(v):,}")
print()
display(val1.head(3))
display(val2.head(3))
display(val5.head(3))
display(val6.head(3))


# ## Task 1 - Rating prediction (user, item)
# 
# Predict `rating` for a `(user, item)` pair. Baseline to beat: public **0.7429**, private **0.7738** (MSE).
# 
# **Final model: bias + item-item kNN features + user/item distribution features -> XGBoost.**
# 
# 1. Fit an additive bias model `mu + b_u + b_i` with shrinkage, selecting `lam_u`, `lam_i` on
#    validation.
# 2. Build a binary user x item matrix and keep the top `K` cosine neighbours per item. For each
#    `(user, item)`, compute a shrunk similarity-weighted average of the user's residuals on the
#    item's neighbours, plus support features (`sum |sim|`, neighbour count, max/mean similarity).
# 3. Add user and item rating-distribution features: mean, standard deviation, log count,
#    low-rating fraction, and the six rating-class proportions. Training rows use leave-one-out
#    statistics; validation/test rows use the full fit.
# 4. Train XGBoost on the rating with cross-fitted bias and kNN features, then refit on all
#    training rows.
# 
# Validation: **0.8713 RMSE** (bias) -> **0.8601 RMSE** (bias + kNN) -> **0.8507 RMSE**
# (feature stack), i.e. **0.7236 MSE**; a second split (seed 1234) gives 0.7242 MSE. The distribution features matter: ratings 0/1 are only
# 3.4% of rows but a large share of the squared error, and the plain bias model predicts very
# few of them. The final model writes `predictions/task_1_predictions.csv`.
# 

# In[10]:


D, T = TRAIN[1], TEST[1]
print(D.head(3), "\n")
print(f"train {len(D):,} rows | {D['user'].nunique():,} users | {D['item'].nunique():,} items")
print(f"mean rating {D['rating'].mean():.4f} | std {D['rating'].std():.4f}")


# In[11]:


# --- Rating-model helpers, shared by tasks 1 and 3 -------------------------
# The baseline prints MSE (sse / n) under the label "Error", so we report both.


def fit_bias_model(fit_df, lam_u=10.0, lam_i=10.0, n_iters=5):
    """mu + b_u + b_i, fitted by alternating least squares with shrinkage."""
    mu = float(fit_df["rating"].mean())
    n_u = fit_df["user"].value_counts()
    n_i = fit_df["item"].value_counts()
    b_u = pd.Series(0.0, index=n_u.index)
    b_i = pd.Series(0.0, index=n_i.index)
    u = fit_df["user"].to_numpy()
    i = fit_df["item"].to_numpy()
    r = fit_df["rating"].to_numpy(dtype=float)
    for _ in range(n_iters):
        resid = r - mu - b_i.reindex(i).fillna(0.0).to_numpy()
        b_u = pd.Series(resid).groupby(u).sum().div(lam_u + n_u).reindex(n_u.index)
        resid = r - mu - b_u.reindex(u).fillna(0.0).to_numpy()
        b_i = pd.Series(resid).groupby(i).sum().div(lam_i + n_i).reindex(n_i.index)
    return {"mu": mu, "b_u": b_u, "b_i": b_i}


def predict_bias(model, df):
    est = (model["mu"]
           + df["user"].map(model["b_u"]).fillna(0.0)
           + df["item"].map(model["b_i"]).fillna(0.0))
    return est.clip(0, 5).to_numpy()


# In[12]:


LAMBDAS = [2, 5, 10, 25, 50]

t0 = time.time()
bias_grid_1 = {}
for lam_u in LAMBDAS:
    for lam_i in LAMBDAS:
        m = fit_bias_model(fit1, lam_u, lam_i, n_iters=4)
        bias_grid_1[(lam_u, lam_i)] = rmse(val1["rating"], predict_bias(m, val1))
print(f"bias grid: {len(bias_grid_1)} fits in {time.time() - t0:.0f}s\n")

display(pd.DataFrame(
    [[bias_grid_1[(lu, li)] for li in LAMBDAS] for lu in LAMBDAS],
    index=[f"lam_u={v}" for v in LAMBDAS],
    columns=[f"lam_i={v}" for v in LAMBDAS],
).round(4))

best_bias_1 = min(bias_grid_1, key=bias_grid_1.get)
print(f"best bias: lam_u={best_bias_1[0]}, lam_i={best_bias_1[1]}, "
      f"RMSE={bias_grid_1[best_bias_1]:.4f}")


# ### Item-item kNN on the bias residual
# 
# The tuned bias model leaves a residual with sd ~0.84. An item-item neighbourhood model
# captures the remaining local signal:
# 
# * subtract the bias prediction from every training rating;
# * build a binary user x item matrix, keep the top `K` cosine neighbours per item;
# * estimate a residual as the similarity-weighted average of the user's residuals
#   on those neighbours, divided by `(sum |sim| + lam)` to shrink thin neighbourhoods;
# * add a fraction `w` of that estimate to the bias prediction.
# 
# Validation: 0.8713 (bias) -> 0.8601 (kNN). The kNN estimate and support features then feed
# the feature-stack model below.
# 

# In[13]:


# --- Item-item kNN on the bias residual ------------------------------------
import scipy.sparse as sp
from implicit.nearest_neighbours import all_pairs_knn

KNN_K, KNN_LAM, KNN_W = 100, 50.0, 0.6


def knn_residual_model(fit_df, target_df, bias_model,
                       K=KNN_K, lam=KNN_LAM, weight=KNN_W):
    """Bias prediction plus a shrunk item-item kNN estimate of its residual."""
    users = fit_df["user"].unique()
    items = fit_df["item"].unique()
    u_idx = {u: k for k, u in enumerate(users)}
    i_idx = {it: k for k, it in enumerate(items)}

    rows = fit_df["user"].map(u_idx).to_numpy()
    cols = fit_df["item"].map(i_idx).to_numpy()
    B = sp.csr_matrix((np.ones(len(fit_df)), (rows, cols)),
                      shape=(len(users), len(items)))
    S = all_pairs_knn(B, K=K, show_progress=False).tocsr()

    resid = fit_df["rating"].to_numpy(dtype=float) - predict_bias(bias_model, fit_df)
    tmp = fit_df[["user", "item"]].copy()
    tmp["resid"] = resid
    user_resid = {u: dict(zip(g["item"], g["resid"]))
                  for u, g in tmp.groupby("user", sort=False)}

    t_users = target_df["user"].to_numpy()
    t_items = target_df["item"].to_numpy()
    ptr, ind, dat = S.indptr, S.indices, S.data
    est = np.zeros(len(target_df))
    for n in range(len(target_df)):
        k = i_idx.get(t_items[n])
        ur = user_resid.get(t_users[n])
        if k is None or ur is None:
            continue
        num = den = 0.0
        for p in range(ptr[k], ptr[k + 1]):
            rj = ur.get(items[ind[p]])
            if rj is not None:
                s = dat[p]
                num += s * rj
                den += abs(s)
        if den > 0:
            est[n] = num / (den + lam)

    base = predict_bias(bias_model, target_df)
    return np.clip(base + weight * est, 0, 5)


t0 = time.time()
bias_fit1 = fit_bias_model(fit1, best_bias_1[0], best_bias_1[1], n_iters=4)
knn_pred_1 = knn_residual_model(fit1, val1, bias_fit1)
knn_rmse_1 = rmse(val1["rating"], knn_pred_1)
print(f"item-item kNN (K={KNN_K}, lam={KNN_LAM}, w={KNN_W}): "
      f"RMSE {knn_rmse_1:.4f} ({time.time() - t0:.0f}s)")


# ### Feature-stack XGBoost
# 
# A fixed global blend `w=0.6` is too rigid: the right amount of shrinkage depends on how much
# support the neighbourhood has. Instead, build a small feature matrix and let XGBoost learn how
# much to trust each signal:
# 
# * user/item distribution features (leave-one-out on training rows);
# * the bias prediction;
# * the kNN residual estimate and support (`sum |sim|`, neighbour count, max/mean similarity);
# * `bias + 0.6 * knn_est`.
# 
# Bias and kNN features are **cross-fitted** for training rows (5 folds), so no row is scored by
# a model that saw its rating. Validation and test features use the full fit. The booster is
# trained with squared error and selected on validation.
# 

# In[14]:


# --- Task 1 feature stack: distribution + kNN support features -------------
def t1_build_stats(df, key, prefix):
    """Per-key rating counts and distribution, indexed by user/item."""
    r = df["rating"].to_numpy(dtype=float)
    low = (r <= 1).astype(float)
    g = pd.DataFrame({"key": df[key].to_numpy(), "r": r, "low": low, "r2": r * r})
    a = g.groupby("key").agg(cnt=("r", "size"), sum=("r", "sum"),
                             sumsq=("r2", "sum"), low=("low", "sum"))
    for v in range(6):
        a[f"c{v}"] = g.assign(one=(g.r == v).astype(float)).groupby("key")["one"].sum()
    a.columns = [f"{prefix}_{c}" for c in a.columns]
    return a


def t1_static_features(df, ua, ia, bias_pred, loo_own=None):
    """User/item distribution features. `loo_own` is the row rating for training rows."""
    out = {}
    for key, a, prefix in [("user", ua, "u"), ("item", ia, "i")]:
        m = a.reindex(df[key].to_numpy()).fillna(0.0)
        cnt = m[f"{prefix}_cnt"].to_numpy(float)
        s = m[f"{prefix}_sum"].to_numpy(float)
        ss = m[f"{prefix}_sumsq"].to_numpy(float)
        low = m[f"{prefix}_low"].to_numpy(float)
        counts = [m[f"{prefix}_c{v}"].to_numpy(float) for v in range(6)]
        if loo_own is not None:
            cnt = np.maximum(cnt - 1, 1)
            s = s - loo_own
            ss = ss - loo_own * loo_own
            low = low - (loo_own <= 1)
            counts = [c - (loo_own == v) for v, c in enumerate(counts)]
        mean = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)
        var = np.where(cnt > 1, ss / np.maximum(cnt, 1) - mean * mean, 0.0)
        out[f"{prefix}_mean"] = mean
        out[f"{prefix}_std"] = np.sqrt(np.maximum(var, 0))
        out[f"{prefix}_logcnt"] = np.log1p(cnt)
        out[f"{prefix}_lowfrac"] = np.where(cnt > 0, low / np.maximum(cnt, 1), 0.0)
        for v, c in enumerate(counts):
            out[f"{prefix}_p{v}"] = np.where(cnt > 0, c / np.maximum(cnt, 1), 0.0)
    out["bias"] = bias_pred
    return pd.DataFrame(out)


def t1_knn_features(fit_df, target_df, bias_model, K=KNN_K, lam=KNN_LAM):
    """Item-item kNN residual estimate plus support features."""
    users = fit_df["user"].unique()
    items = fit_df["item"].unique()
    u_idx = {u: k for k, u in enumerate(users)}
    i_idx = {it: k for k, it in enumerate(items)}
    B = sp.csr_matrix((np.ones(len(fit_df)), (fit_df["user"].map(u_idx),
                                               fit_df["item"].map(i_idx))),
                      shape=(len(users), len(items)))
    S = all_pairs_knn(B, K=K, show_progress=False).tocsr()
    resid = fit_df["rating"].to_numpy(dtype=float) - predict_bias(bias_model, fit_df)
    tmp = fit_df[["user", "item"]].copy()
    tmp["r"] = resid
    ur = {u: dict(zip(g["item"], g["r"])) for u, g in tmp.groupby("user", sort=False)}
    ptr, ind, dat = S.indptr, S.indices, S.data
    n_rows = len(target_df)
    num = np.zeros(n_rows)
    den = np.zeros(n_rows)
    nn = np.zeros(n_rows)
    mx = np.zeros(n_rows)
    for n, (u, i) in enumerate(zip(target_df["user"].to_numpy(),
                                   target_df["item"].to_numpy())):
        k = i_idx.get(i)
        dct = ur.get(u)
        if k is None or dct is None:
            continue
        for p in range(ptr[k], ptr[k + 1]):
            j = items[ind[p]]
            if j == i:
                continue
            rj = dct.get(j)
            if rj is not None:
                s = dat[p]
                num[n] += s * rj
                den[n] += abs(s)
                nn[n] += 1
                mx[n] = max(mx[n], abs(s))
    mean_s = np.divide(den, nn, out=np.zeros_like(den), where=nn > 0)
    est = num / (den + lam)
    return pd.DataFrame({"knn_est": est, "knn_den": den, "knn_n": nn,
                         "knn_max": mx, "knn_mean": mean_s})


def t1_oof_features(fit_df, k=5):
    """Cross-fitted bias predictions and kNN features for every training row."""
    rng = np.random.default_rng(SEED)
    folds = np.array_split(rng.permutation(len(fit_df)), k)
    bias_oof = np.zeros(len(fit_df))
    knn_oof = np.zeros((len(fit_df), 5))
    for j, idx in enumerate(folds):
        rest = np.concatenate([folds[m] for m in range(k) if m != j])
        sub = fit_df.iloc[rest]
        target = fit_df.iloc[idx]
        print(f"  fold {j + 1}/{k}: fit {len(sub):,}, target {len(target):,}", flush=True)
        m = fit_bias_model(sub, best_bias_1[0], best_bias_1[1], n_iters=4)
        bias_oof[idx] = predict_bias(m, target)
        knn_oof[idx] = t1_knn_features(sub, target, m).to_numpy()
    cols = ["knn_est", "knn_den", "knn_n", "knn_max", "knn_mean"]
    return bias_oof, pd.DataFrame(knn_oof, columns=cols)


print("building task 1 distribution features ...", flush=True)
ua1 = t1_build_stats(fit1, "user", "u")
ia1 = t1_build_stats(fit1, "item", "i")

print("building cross-fitted bias + kNN features ...", flush=True)
t0 = time.time()
bias_oof1, knn_oof1 = t1_oof_features(fit1)
print(f"OOF features done ({time.time() - t0:.0f}s)", flush=True)

X1_train = pd.concat([
    t1_static_features(fit1, ua1, ia1, bias_oof1,
                       loo_own=fit1["rating"].to_numpy(dtype=float)),
    knn_oof1,
], axis=1)
X1_train["knn_pred"] = X1_train["bias"] + KNN_W * X1_train["knn_est"]

bias_val1 = predict_bias(bias_fit1, val1)
knn_val1 = t1_knn_features(fit1, val1, bias_fit1)
X1_val = pd.concat([
    t1_static_features(val1, ua1, ia1, bias_val1),
    knn_val1,
], axis=1)
X1_val["knn_pred"] = X1_val["bias"] + KNN_W * X1_val["knn_est"]

y1_train = fit1["rating"].to_numpy(dtype=float)
y1_val = val1["rating"].to_numpy(dtype=float)
print(f"task 1 feature matrices: train {X1_train.shape}, val {X1_val.shape}")
print(f"single kNN reference RMSE: {knn_rmse_1:.4f}")


# In[15]:


# --- Train the task 1 feature-stack model ----------------------------------
from xgboost import XGBRegressor

XGB1_FIXED = dict(subsample=0.8, colsample_bytree=0.8, min_child_weight=200,
                  reg_lambda=5.0, tree_method="hist", n_jobs=-1,
                  random_state=SEED)
XGB1_CONFIGS = [(5, 300, 0.04), (6, 500, 0.03)]

best_mse_1, best_cfg_1 = 1e9, None
for depth, trees, lr in XGB1_CONFIGS:
    t0 = time.time()
    model = XGBRegressor(n_estimators=trees, max_depth=depth, learning_rate=lr,
                         objective="reg:squarederror", **XGB1_FIXED)
    model.fit(X1_train, y1_train)
    pred = np.clip(model.predict(X1_val), 0, 5)
    mse = float(np.mean((y1_val - pred) ** 2))
    print(f"depth={depth} trees={trees} lr={lr}: validation MSE {mse:.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    if mse < best_mse_1:
        best_mse_1, best_cfg_1 = mse, (depth, trees, lr)

print(f"-> using feature stack (depth={best_cfg_1[0]}, trees={best_cfg_1[1]}, "
      f"lr={best_cfg_1[2]}) validation MSE {best_mse_1:.4f}")

# Refit on all training rows. Rebuild the cross-fitted features on the full file
# so every training row still gets an honest bias and kNN margin.
print("rebuilding task 1 features on all training rows ...", flush=True)
ua1_full = t1_build_stats(TRAIN[1], "user", "u")
ia1_full = t1_build_stats(TRAIN[1], "item", "i")
bias_oof1_full, knn_oof1_full = t1_oof_features(TRAIN[1])

X1_full = pd.concat([
    t1_static_features(TRAIN[1], ua1_full, ia1_full, bias_oof1_full,
                       loo_own=TRAIN[1]["rating"].to_numpy(dtype=float)),
    knn_oof1_full,
], axis=1)
X1_full["knn_pred"] = X1_full["bias"] + KNN_W * X1_full["knn_est"]

bias_full1 = fit_bias_model(TRAIN[1], best_bias_1[0], best_bias_1[1], n_iters=4)
bias_test1 = predict_bias(bias_full1, TEST[1])
knn_test1 = t1_knn_features(TRAIN[1], TEST[1], bias_full1)
X1_test = pd.concat([
    t1_static_features(TEST[1], ua1_full, ia1_full, bias_test1),
    knn_test1,
], axis=1)
X1_test["knn_pred"] = X1_test["bias"] + KNN_W * X1_test["knn_est"]

y1_full = TRAIN[1]["rating"].to_numpy(dtype=float)
final_1 = XGBRegressor(n_estimators=best_cfg_1[1], max_depth=best_cfg_1[0],
                       learning_rate=best_cfg_1[2], objective="reg:squarederror",
                       **XGB1_FIXED)
final_1.fit(X1_full, y1_full)
pred1 = np.clip(final_1.predict(X1_test), 0, 5)

print(f"task 1 | validation MSE = {best_mse_1:.4f} "
      f"(RMSE {best_mse_1 ** 0.5:.4f})")
print("first predictions:", pred1[:5].round(3))
write_predictions(1, pred1)
check_output(1)


# ## Task 2 - Interaction prediction (user, item1, item2)
# 
# Decide which of two items the user interacted with. Baseline: public **0.8716**, private **0.8736** (accuracy).
# 
# **What the test set tells us.** Both columns of the test pairs have a mean training count of
# about **200**, essentially the size-biased item mean (`sum n_i^2 / sum n_i = 208.7`), and a
# median of ~57. So the negative item is sampled **proportional to popularity**, not uniformly.
# A uniform-negative split makes popularity look strong (0.76) and overstates every ranker; the
# popularity-weighted split above reproduces the real difficulty (baseline BPR 0.876 - the
# leaderboard is 0.8716/0.8736).
# 
# **Final model.** A 3-seed ensemble of
# `implicit.bpr.BayesianPersonalizedRanking` on the binary user x item matrix: 384 factors,
# 300 epochs, learning rate 0.05, regularization 0.01. Each seed's score difference is
# standardized before averaging, then the higher-scoring item is chosen. Validation accuracy:
# **0.9347**. The final models are refit on all training rows and written to
# `predictions/task_2_predictions.csv`.
# 

# In[16]:


D, T = TRAIN[2], TEST[2]
print(D.head(3), "\n")
print(T.head(3), "\n")
print(f"train {len(D):,} rows | test {len(T):,} rows")


# In[17]:


# --- BPR on the binary interaction matrix ----------------------------------
import scipy.sparse as sp
from implicit.bpr import BayesianPersonalizedRanking

BPR_KW = dict(factors=384, iterations=300, learning_rate=0.05, regularization=0.01)
BPR_SEEDS = (67, 158, 999)


def fit_bpr(fit_df, seed=SEED, **kwargs):
    users = fit_df["user"].unique()
    items = fit_df["item"].unique()
    u_idx = {u: k for k, u in enumerate(users)}
    i_idx = {it: k for k, it in enumerate(items)}
    rows = fit_df["user"].map(u_idx).to_numpy()
    cols = fit_df["item"].map(i_idx).to_numpy()
    X = sp.csr_matrix((np.ones(len(fit_df), dtype=np.float64), (rows, cols)),
                      shape=(len(users), len(items)))
    model = BayesianPersonalizedRanking(random_state=seed, num_threads=0, **kwargs)
    model.fit(X, show_progress=False)
    return model, u_idx, i_idx


def bpr_score_difference(model, u_idx, i_idx, target_df):
    '''score(item1) - score(item2); positive means item1 is more likely.'''
    u = target_df["user"].map(u_idx).to_numpy()
    i1 = target_df["item1"].map(i_idx).to_numpy()
    i2 = target_df["item2"].map(i_idx).to_numpy()
    s1 = np.einsum("ij,ij->i", model.user_factors[u], model.item_factors[i1])
    s2 = np.einsum("ij,ij->i", model.user_factors[u], model.item_factors[i2])
    return s1 - s2


def ensemble_which(target_df, diffs):
    '''Average per-seed score differences (each standardised) and pick a side.'''
    z = np.mean([d / (np.std(d) + 1e-9) for d in diffs], axis=0)
    return np.where(z >= 0, target_df["item1"].to_numpy(), target_df["item2"].to_numpy())


t0 = time.time()
val_diffs2 = []
for seed in BPR_SEEDS:
    model, u_idx, i_idx = fit_bpr(fit2, seed=seed, **BPR_KW)
    d = bpr_score_difference(model, u_idx, i_idx, val2)
    val_diffs2.append(d)
    print(f"  BPR seed {seed}: {accuracy(val2['which'], ensemble_which(val2, [d])):.4f}",
          flush=True)

val_pred2 = ensemble_which(val2, val_diffs2)
bpr_acc2 = accuracy(val2["which"], val_pred2)
print(f"BPR {len(BPR_SEEDS)}-seed ensemble: {bpr_acc2:.4f} ({time.time() - t0:.0f}s)")


# In[18]:


t0 = time.time()
test_diffs2 = []
for seed in BPR_SEEDS:
    model, u_idx, i_idx = fit_bpr(TRAIN[2], seed=seed, **BPR_KW)
    test_diffs2.append(bpr_score_difference(model, u_idx, i_idx, TEST[2]))
    print(f"  refit seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

pred2 = ensemble_which(TEST[2], test_diffs2)
print(f"test: picked item1 in {np.mean(pred2 == TEST[2]['item1'].to_numpy()):.3f} of rows")
write_predictions(2, pred2)
check_output(2)


# ## Task 3 - Rating prediction with timestamp
# 
# Same target as task 1, but `timestamp` is given for each test pair. Baselines: public **0.9820**, private **0.9582** (MSE - this sample is harder than task 1).
# 
# **Final model: tuned bias + time-aware XGBoost on the residual.**
# 
# * Fit the same shrunk bias model as task 1, selecting `lam_u`, `lam_i` on validation.
# * Build static user/item aggregates and point-in-time history features from what the user and
#   item looked like strictly before the query timestamp: counts, means, standard deviations,
#   recency, trailing 7/30-day activity, drift, and the global rating trend.
# * Train XGBoost on the residual of a cross-fitted bias model, so each training row gets an
#   honest margin. At prediction time, add the booster output to the bias margin and clip to
#   `[0, 5]`.
# 
# Validation: **0.9569 RMSE** (bias) -> **0.9456 RMSE** (bias + XGBoost), i.e. **0.8942 MSE**.
# The final model is refit on all training rows and written to `predictions/task_3_predictions.csv`.
# 

# In[19]:


D, T = TRAIN[3], TEST[3]
print(D.head(3), "\n")
print(T.head(3), "\n")
print(f"train {len(D):,} rows | test {len(T):,} rows")
print(f"timestamp span: {D['timestamp'].min():,} .. {D['timestamp'].max():,}")


# In[20]:


t0 = time.time()
bias_grid_3 = {}
for lam_u in LAMBDAS:
    for lam_i in LAMBDAS:
        m = fit_bias_model(fit3, lam_u, lam_i, n_iters=4)
        bias_grid_3[(lam_u, lam_i)] = rmse(val3["rating"], predict_bias(m, val3))
print(f"bias grid: {len(bias_grid_3)} fits in {time.time() - t0:.0f}s\n")

display(pd.DataFrame(
    [[bias_grid_3[(lu, li)] for li in LAMBDAS] for lu in LAMBDAS],
    index=[f"lam_u={v}" for v in LAMBDAS],
    columns=[f"lam_i={v}" for v in LAMBDAS],
).round(4))

best_bias_3 = min(bias_grid_3, key=bias_grid_3.get)
print(f"best bias: lam_u={best_bias_3[0]}, lam_i={best_bias_3[1]}, "
      f"RMSE={bias_grid_3[best_bias_3]:.4f}")


# ### Time-aware XGBoost on the bias residual
# 
# Static user/item aggregates cannot capture drift: a user's taste changes, items
# have life cycles, and the same pair rated a year apart may deserve a different
# score. For every query we therefore also compute what the user and the item
# looked like **strictly before** its timestamp, using only fit history:
# 
# * counts / mean / std of past ratings, and the same for strictly-future ratings
#   (their difference is a drift signal),
# * days since the previous rating, fraction of history elapsed, counts in the
#   last 7 and 30 days,
# * a global rating trend (mean of all fit ratings before `t`).
# 
# On top of that, the final model adds the Task 1 feature stack:
# 
# * user/item rating-distribution features (low-rating fraction and rating-class
#   proportions);
# * item-item kNN residual estimates and support features (`knn_est`, `knn_den`,
#   `knn_n`, `knn_max`, `knn_mean`, and `bias + 0.6 * knn_est`);
# * time-aware kNN features: before-only and after-only residuals, before-minus-
#   after drift, and exponentially decayed residuals at 30 / 90 / 365-day scales.
# 
# Bias and kNN features are **cross-fitted** over five folds for every training
# row, so no row is scored by a model that saw its rating. Validation/test
# features use the full fit. The booster still predicts the bias residual and
# adds the full-fit bias back at prediction time.
# 
# Validation: bias 0.9569 RMSE -> time features 0.9456 -> static distribution +
# kNN 0.9397 -> time-aware kNN **0.9348 RMSE (0.8739 MSE)**. The time-aware block
# uses only neighbour ratings before / after the query timestamp, a
# before-minus-after drift, and exponential decay weights at 30 / 90 / 365-day
# scales. Seeds 1234 and 999 confirm the gain (**0.8753** and **0.8715** MSE).
# The decay block is the main new signal. Selected config: depth 5, 300 trees,
# lr 0.04.
# 

# In[21]:


# --- Point-in-time feature builder, shared by validation and the final refit ---
DAY = 86400.0


def _asof_table(fit_df, key):
    """Per-key sorted timestamps, cumulative rating sum and sum of squares."""
    tab = {}
    for k, sub in fit_df.groupby(key, sort=False):
        t = sub["timestamp"].to_numpy(dtype=np.int64)
        r = sub["rating"].to_numpy(dtype=float)
        order = np.argsort(t, kind="mergesort")
        t, r = t[order], r[order]
        tab[k] = (t, np.concatenate(([0.0], np.cumsum(r))),
                  np.concatenate(([0.0], np.cumsum(r * r))))
    return tab


def _asof_features(frame, key, tab, prefix):
    """History stats strictly before / strictly after each row's timestamp."""
    frame = frame.reset_index(drop=True)
    n = len(frame)
    names = ("cnt_before", "mean_before", "std_before", "mean_after", "drift",
             "last_rating", "days_since_last", "frac_history", "cnt_30d", "cnt_7d")
    res = {name: np.full(n, np.nan) for name in names}

    for k, sub in frame.groupby(key, sort=False):
        idx = sub.index.to_numpy()
        t = sub["timestamp"].to_numpy(dtype=np.int64)
        ts, cs, css = tab[k]
        nk = len(ts)
        k1 = np.searchsorted(ts, t, side="left")
        k2 = np.searchsorted(ts, t, side="right")
        k30 = np.searchsorted(ts, t - 30 * DAY, side="left")
        k7 = np.searchsorted(ts, t - 7 * DAY, side="left")

        cnt_b = k1.astype(float)
        cnt_a = (nk - k2).astype(float)
        sum_b = cs[k1]
        sum_a = cs[-1] - cs[k2]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_b = np.where(cnt_b > 0, sum_b / cnt_b, np.nan)
            mean_a = np.where(cnt_a > 0, sum_a / cnt_a, np.nan)
            var_b = np.where(cnt_b > 1, css[k1] / cnt_b - mean_b ** 2, np.nan)

        last_val = np.full(len(t), np.nan)
        last_t = np.full(len(t), np.nan)
        ok = k1 > 0
        if ok.any():
            last_val[ok] = cs[k1[ok]] - cs[k1[ok] - 1]
            last_t[ok] = ts[k1[ok] - 1]

        res["cnt_before"][idx] = np.log1p(cnt_b)
        res["mean_before"][idx] = mean_b
        res["std_before"][idx] = np.sqrt(np.maximum(var_b, 0.0))
        res["mean_after"][idx] = mean_a
        res["drift"][idx] = mean_a - mean_b
        res["last_rating"][idx] = last_val
        res["days_since_last"][idx] = (t - last_t) / DAY
        res["frac_history"][idx] = cnt_b / np.maximum(nk, 1)
        res["cnt_30d"][idx] = np.log1p(k1 - k30)
        res["cnt_7d"][idx] = np.log1p(k1 - k7)

    return pd.DataFrame({f"{prefix}_{name}": v for name, v in res.items()})


def make_feature_builder(fit_df, lam=5.0):
    """Return transform(frame, is_fit=False) that only uses fit_df history."""
    mu = float(fit_df["rating"].mean())
    gu = fit_df.groupby("user")["rating"].agg(["sum", "count", "std"])
    gi = fit_df.groupby("item")["rating"].agg(["sum", "count", "std"])
    ut = fit_df.groupby("user")["timestamp"].agg(["mean", "min", "max", "std"])
    user_tab = _asof_table(fit_df, "user")
    item_tab = _asof_table(fit_df, "item")

    gt = fit_df.sort_values("timestamp")
    gts = gt["timestamp"].to_numpy(dtype=np.int64)
    gcs = np.concatenate(([0.0], np.cumsum(gt["rating"].to_numpy(dtype=float))))

    def transform(frame, is_fit=False):
        frame = frame.reset_index(drop=True)
        u_sum = frame["user"].map(gu["sum"]).fillna(0.0)
        u_cnt = frame["user"].map(gu["count"]).fillna(0.0)
        u_std = frame["user"].map(gu["std"]).fillna(0.0)
        i_sum = frame["item"].map(gi["sum"]).fillna(0.0)
        i_cnt = frame["item"].map(gi["count"]).fillna(0.0)
        i_std = frame["item"].map(gi["std"]).fillna(0.0)

        if is_fit:
            # Leave-one-out means: do not let a row's own rating define its feature.
            own = frame["rating"].to_numpy(dtype=float)
            u_mean = (u_sum - own + lam * mu) / (u_cnt - 1 + lam)
            i_mean = (i_sum - own + lam * mu) / (i_cnt - 1 + lam)
        else:
            u_mean = (u_sum + lam * mu) / (u_cnt + lam)
            i_mean = (i_sum + lam * mu) / (i_cnt + lam)

        t = frame["timestamp"].astype(float)
        t_mean = frame["user"].map(ut["mean"]).fillna(t)
        t_min = frame["user"].map(ut["min"]).fillna(t)
        t_max = frame["user"].map(ut["max"]).fillna(t)
        k = np.searchsorted(gts, frame["timestamp"].to_numpy(dtype=np.int64), side="left")
        with np.errstate(invalid="ignore", divide="ignore"):
            trend = np.where(k > 0, gcs[k] / np.maximum(k, 1), mu)

        static = pd.DataFrame({
            "u_mean": u_mean, "i_mean": i_mean,
            "u_cnt": np.log1p(u_cnt), "i_cnt": np.log1p(i_cnt),
            "u_std": u_std, "i_std": i_std,
            "diff": u_mean - i_mean,
            "t_rel_user_mean": t - t_mean,
            "t_since_user_first": t - t_min,
            "t_until_user_last": t_max - t,
            "user_t_std": frame["user"].map(ut["std"]).fillna(0.0),
            "year": pd.to_datetime(t, unit="s", errors="coerce").dt.year.fillna(-1),
            "global_trend": trend,
        })
        hist = pd.concat([_asof_features(frame, "user", user_tab, "u"),
                          _asof_features(frame, "item", item_tab, "i")], axis=1)
        return pd.concat([static, hist], axis=1)

    return transform


# In[22]:


# --- Task 3: time-aware features + distribution + time-aware kNN ------------
import scipy.sparse as sp
from implicit.nearest_neighbours import all_pairs_knn
from xgboost import XGBRegressor

T3_KNN_K, T3_KNN_LAM, T3_KNN_W = 25, 100.0, 0.6
T3_TAUS = (30.0, 90.0, 365.0)
T3_KNN_COLS = [
    "knn_est", "knn_den", "knn_n", "knn_max", "knn_mean",
    "knn_before_est", "knn_before_den", "knn_before_n",
    "knn_after_est", "knn_after_den", "knn_after_n",
    "knn_drift",
    "knnd30_est", "knnd30_den",
    "knnd90_est", "knnd90_den",
    "knnd365_est", "knnd365_den",
]


def t3_time_knn_features(fit_df, target_df, bias_model,
                         K=T3_KNN_K, lam=T3_KNN_LAM):
    """Static item-item kNN plus before/after/decayed versions."""
    users = fit_df["user"].unique()
    items = fit_df["item"].unique()
    u_idx = {u: k for k, u in enumerate(users)}
    i_idx = {it: k for k, it in enumerate(items)}
    B = sp.csr_matrix(
        (np.ones(len(fit_df)), (fit_df["user"].map(u_idx),
                                fit_df["item"].map(i_idx))),
        shape=(len(users), len(items)),
    )
    S = all_pairs_knn(B, K=K, show_progress=False).tocsr()
    resid = fit_df["rating"].to_numpy(dtype=float) - predict_bias(bias_model, fit_df)
    tmp = fit_df[["user", "item", "timestamp"]].copy()
    tmp["r"] = resid
    ur = {
        u: dict(zip(g["item"], zip(g["r"], g["timestamp"])))
        for u, g in tmp.groupby("user", sort=False)
    }
    ptr, ind, dat = S.indptr, S.indices, S.data
    n_rows = len(target_df)
    out = {c: np.zeros(n_rows) for c in T3_KNN_COLS}
    target_users = target_df["user"].to_numpy()
    target_items = target_df["item"].to_numpy()
    target_ts = target_df["timestamp"].to_numpy(dtype=np.int64)

    for n, (u, i, t) in enumerate(zip(target_users, target_items, target_ts)):
        k = i_idx.get(i)
        dct = ur.get(u)
        if k is None or dct is None:
            continue
        num = den = nn = mx = 0.0
        bnum = bden = bnn = 0.0
        anum = aden = ann = 0.0
        dnum = [0.0, 0.0, 0.0]
        dden = [0.0, 0.0, 0.0]
        for p in range(ptr[k], ptr[k + 1]):
            j = items[ind[p]]
            if j == i:
                continue
            item_data = dct.get(j)
            if item_data is None:
                continue
            rj, tj = item_data
            s = dat[p]
            as_ = abs(s)
            num += s * rj
            den += as_
            nn += 1
            mx = max(mx, as_)
            dt_days = (tj - t) / DAY
            if dt_days < 0:
                bnum += s * rj
                bden += as_
                bnn += 1
            elif dt_days > 0:
                anum += s * rj
                aden += as_
                ann += 1
            adt = abs(dt_days)
            for q, tau in enumerate(T3_TAUS):
                w = np.exp(-adt / tau)
                dnum[q] += s * rj * w
                dden[q] += as_ * w
        out["knn_est"][n] = num / (den + lam)
        out["knn_den"][n] = den
        out["knn_n"][n] = nn
        out["knn_max"][n] = mx
        out["knn_mean"][n] = den / nn if nn else 0.0
        out["knn_before_est"][n] = bnum / (bden + lam)
        out["knn_before_den"][n] = bden
        out["knn_before_n"][n] = bnn
        out["knn_after_est"][n] = anum / (aden + lam)
        out["knn_after_den"][n] = aden
        out["knn_after_n"][n] = ann
        out["knn_drift"][n] = out["knn_before_est"][n] - out["knn_after_est"][n]
        for q, name in enumerate(("30", "90", "365")):
            out[f"knnd{name}_est"][n] = dnum[q] / (dden[q] + lam)
            out[f"knnd{name}_den"][n] = dden[q]
    return pd.DataFrame(out)


def t3_oof_knn(fit_df, k=5, K=T3_KNN_K, lam=T3_KNN_LAM):
    """Cross-fitted bias predictions and time-aware kNN features."""
    rng = np.random.default_rng(SEED)
    folds = np.array_split(rng.permutation(len(fit_df)), k)
    bias_oof = np.zeros(len(fit_df))
    knn_oof = np.zeros((len(fit_df), len(T3_KNN_COLS)))
    for j, idx in enumerate(folds):
        rest = np.concatenate([folds[m] for m in range(k) if m != j])
        sub = fit_df.iloc[rest]
        target = fit_df.iloc[idx]
        print(f"  fold {j + 1}/{k}: fit {len(sub):,}, target {len(target):,}",
              flush=True)
        m = fit_bias_model(sub, best_bias_3[0], best_bias_3[1], n_iters=4)
        bias_oof[idx] = predict_bias(m, target)
        knn_oof[idx] = t3_time_knn_features(
            sub, target, m, K=K, lam=lam
        ).to_numpy()
    return bias_oof, pd.DataFrame(knn_oof, columns=T3_KNN_COLS)


def t3_knn_block(bias_pred, knn):
    block = knn.copy()
    block["knn_pred"] = bias_pred + T3_KNN_W * block["knn_est"]
    return block


t0 = time.time()
oof3, knn_oof3 = t3_oof_knn(fit3)
bias_fit3 = fit_bias_model(fit3, best_bias_3[0], best_bias_3[1], n_iters=4)
bias_val3 = predict_bias(bias_fit3, val3)
print(f"cross-fitted bias {time.time() - t0:.0f}s | "
      f"bias RMSE {rmse(val3['rating'], bias_val3):.4f}")

ua3 = t1_build_stats(fit3, "user", "u")
ia3 = t1_build_stats(fit3, "item", "i")
X3_dist_train = t1_static_features(
    fit3, ua3, ia3, oof3, loo_own=fit3["rating"].to_numpy(dtype=float)
).add_prefix("dist_")
X3_dist_val = t1_static_features(val3, ua3, ia3, bias_val3).add_prefix("dist_")

build3 = make_feature_builder(fit3)
t0 = time.time()
X3_time_train = build3(fit3, is_fit=True)
X3_time_val = build3(val3)
print(f"time features {X3_time_train.shape[1]} columns, built in "
      f"{time.time() - t0:.0f}s")

knn_val = t3_time_knn_features(fit3, val3, bias_fit3,
                               K=T3_KNN_K, lam=T3_KNN_LAM)
X3_train = pd.concat(
    [X3_time_train, X3_dist_train, t3_knn_block(oof3, knn_oof3)], axis=1
)
X3_val = pd.concat(
    [X3_time_val, X3_dist_val, t3_knn_block(bias_val3, knn_val)], axis=1
)
y3_resid = fit3["rating"].to_numpy(dtype=float) - oof3
print(f"task 3 feature matrices: train {X3_train.shape}, val {X3_val.shape}")

XGB_FIXED = dict(subsample=0.8, colsample_bytree=0.8, min_child_weight=200,
                 reg_lambda=5.0, tree_method="hist", n_jobs=-1, random_state=SEED)
XGB_CONFIGS_3 = [
    dict(max_depth=4, n_estimators=200, learning_rate=0.05),
    dict(max_depth=4, n_estimators=300, learning_rate=0.04),
    dict(max_depth=5, n_estimators=300, learning_rate=0.04),
]

xgb_grid_3 = {}
for cfg in XGB_CONFIGS_3:
    t0 = time.time()
    m = XGBRegressor(**cfg, **XGB_FIXED)
    m.fit(X3_train, y3_resid)
    pred = np.clip(bias_val3 + m.predict(X3_val), 0, 5)
    key = (cfg["max_depth"], cfg["n_estimators"], cfg["learning_rate"])
    xgb_grid_3[key] = rmse(val3["rating"], pred)
    print(f"{cfg} -> RMSE {xgb_grid_3[key]:.4f} ({time.time() - t0:.0f}s)",
          flush=True)

best_xgb_3 = min(xgb_grid_3, key=xgb_grid_3.get)
print(f"best xgb: depth={best_xgb_3[0]}, trees={best_xgb_3[1]}, "
      f"lr={best_xgb_3[2]}, RMSE={xgb_grid_3[best_xgb_3]:.4f}")


# In[23]:


bias_rmse_3 = bias_grid_3[best_bias_3]
xgb_rmse_3 = xgb_grid_3[best_xgb_3]
print(f"task 3 validation: bias {bias_rmse_3:.4f} | xgb {xgb_rmse_3:.4f}")
print(f"-> using time + distribution + time-aware kNN feature stack "
      f"(depth={best_xgb_3[0]}, trees={best_xgb_3[1]}, lr={best_xgb_3[2]})")

# Refit on all training rows. Every training row gets an honest cross-fitted
# bias and time-aware kNN margin, and the test features use full history.
full_bias_3 = fit_bias_model(TRAIN[3], best_bias_3[0], best_bias_3[1], n_iters=4)
full_oof_3, full_knn_oof_3 = t3_oof_knn(TRAIN[3])
ua3_full = t1_build_stats(TRAIN[3], "user", "u")
ia3_full = t1_build_stats(TRAIN[3], "item", "i")
X3_dist_full = t1_static_features(
    TRAIN[3], ua3_full, ia3_full, full_oof_3,
    loo_own=TRAIN[3]["rating"].to_numpy(dtype=float),
).add_prefix("dist_")
build_full_3 = make_feature_builder(TRAIN[3])
X3_time_full = build_full_3(TRAIN[3], is_fit=True)
X3_time_test = build_full_3(TEST[3])
X3_full = pd.concat(
    [X3_time_full, X3_dist_full, t3_knn_block(full_oof_3, full_knn_oof_3)],
    axis=1,
)

bias_test3 = predict_bias(full_bias_3, TEST[3])
X3_dist_test = t1_static_features(
    TEST[3], ua3_full, ia3_full, bias_test3
).add_prefix("dist_")
knn_test = t3_time_knn_features(
    TRAIN[3], TEST[3], full_bias_3, K=T3_KNN_K, lam=T3_KNN_LAM
)
X3_test = pd.concat(
    [X3_time_test, X3_dist_test, t3_knn_block(bias_test3, knn_test)], axis=1
)

resid_full = TRAIN[3]["rating"].to_numpy(dtype=float) - full_oof_3
cfg_3 = dict(max_depth=best_xgb_3[0], n_estimators=best_xgb_3[1],
             learning_rate=best_xgb_3[2])
final_3 = XGBRegressor(**cfg_3, **XGB_FIXED)
final_3.fit(X3_full, resid_full)
pred3 = np.clip(bias_test3 + final_3.predict(X3_test), 0, 5)

print(f"task 3 | validation MSE = {xgb_rmse_3 ** 2:.4f}")
print("first predictions:", pred3[:5].round(3))
write_predictions(3, pred3)
check_output(3)


# ## Task 4 - Interaction prediction with timestamp
# 
# Same as task 2, with the timestamp of the interaction provided. Baselines: public **0.8036**, private **0.8007** (accuracy).
# 
# **The baseline ignores the timestamp.** Its code is literally "BPR, just ignore the
# timestamp", so 0.80 is a time-blind ranker. The test timestamps are the held-out interaction
# times: 94.7% fall inside the user's training time range (2.5% before the first interaction,
# 2.8% after the last), and the negatives are popularity-weighted (95% of pairs have both items
# unseen). So the timestamp is usable signal, not a future-prediction cutoff.
# 
# **Final model: a time-aware pairwise ranker on top of BPR.**
# 
# For every candidate item we build features from the training history:
# * the BPR user-item affinity (384 factors);
# * global popularity and local popularity around `t`: a +/-45-day count, an exponential
#   kernel with a 7-day scale, and a normalised +/-30-day log-ratio;
# * the item's age at `t` and the gap to its nearest interaction before / after `t`;
# * the item's mean and standard deviation of ratings;
# * bidirectional Markov features from up to five items before and after `t`: backward
#   transition count/probability, forward candidate-to-next transition count/probability,
#   bidirectional sums, reverse transition, and candidate out-degree. The timestamp is a random
#   holdout, so interactions after `t` are legitimate context;
# * time-decayed versions of the backward/forward transition counts with 30/90/365-day kernels,
#   so items closer to `t` contribute more;
# * a small bidirectional BERT4Rec signal: item, position, and target-gap embeddings, two
#   transformer layers at 128 dimensions, trained for 50 epochs with random-window masked-item
#   prediction. BERT alone is weaker than BPR (about 0.874), but it is complementary. The final
#   decision score is `z(ranker) + 0.2 * z(BERT)`; the weight was selected on seed 67 and
#   confirmed on seed 1234.
# 
# The ranker is trained on pairs generated from five disjoint 2% folds: for each fold the other
# 98% is the history, the fold's interactions are positives, and each positive is paired with a
# popularity-weighted unseen item. A logistic regression on the positive-minus-negative feature
# differences learns the weights. At prediction time the BPR feature is the average of the five
# fold models. The validation BERT model is trained on the 98% fit history; the test BERT model
# is trained on the full training file.
# 
# Validation accuracy: **0.9309** (time-aware ranker 0.9275, time-blind 384-factor BPR 0.8817).
# The final model is written to `predictions/task_4_predictions.csv`.
# 

# In[11]:


D, T = TRAIN[4], TEST[4]
print(D.head(3), "\n")
print(T.head(3), "\n")
print(f"train {len(D):,} rows | test {len(T):,} rows")


# In[12]:


import math
import torch
import torch.nn as nn
import torch.nn.functional as F
# --- Task 4: time-aware pairwise ranker on top of BPR ----------------------
from collections import Counter

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DAY = 86400.0
BPR4_KW = dict(factors=384, iterations=300, learning_rate=0.05, regularization=0.01)
FEATS4 = ["global_log", "lp45", "exp7", "lp30_lr", "age_before", "age_after",
          "gap_before", "gap_after", "item_mean", "item_std"]
MARKOV_COLS = ["markov_prev_log", "markov_prev_prob",
               "markov_prev_recent_sum", "markov_prev_recent_max",
               "markov_fwd_last_log", "markov_fwd_last_prob",
               "markov_fwd_recent_sum", "markov_fwd_recent_max",
               "markov_both_log", "markov_both_min", "markov_both_max",
               "markov_rev_last_log", "markov_rev_last_prob",
               "markov_out_log"]
DECAY_TAUS = (30, 90, 365)
DECAY_COLS = []
for _tau in DECAY_TAUS:
    DECAY_COLS += [f"decay_prev_sum_{_tau}", f"decay_prev_max_{_tau}",
                   f"decay_prev_prob_{_tau}", f"decay_fwd_sum_{_tau}",
                   f"decay_fwd_max_{_tau}", f"decay_fwd_prob_{_tau}"]


def bpr_score(model, u_idx, i_idx, users, items):
    '''Score (user, item) pairs; missing IDs fall back to 0.'''
    u = pd.Series(users).map(u_idx).to_numpy()
    i = pd.Series(items).map(i_idx).to_numpy()
    out = np.zeros(len(u))
    ok = ~pd.isna(u) & ~pd.isna(i)
    if ok.any():
        out[ok] = np.einsum("ij,ij->i", model.user_factors[u[ok].astype(int)],
                            model.item_factors[i[ok].astype(int)])
    return out


def bpr_diff(model, u_idx, i_idx, frame):
    return (bpr_score(model, u_idx, i_idx, frame["user"], frame["item1"])
            - bpr_score(model, u_idx, i_idx, frame["user"], frame["item2"]))


def build_item_tables(history):
    '''Per-item sorted timestamps and rating stats, all from one history frame.'''
    item_ts, item_first, item_last = {}, {}, {}
    for i, g in history.groupby("item", sort=False):
        ts = np.sort(g["timestamp"].to_numpy(dtype=np.int64))
        item_ts[i] = ts
        item_first[i] = ts[0]
        item_last[i] = ts[-1]
    gstat = history.groupby("item")["rating"].agg(["mean", "std"])
    gcount = history["item"].value_counts()
    t_lo, t_hi = int(history["timestamp"].min()), int(history["timestamp"].max())
    return dict(item_ts=item_ts, item_first=item_first, item_last=item_last,
                gstat=gstat, gcount=gcount, t_lo=t_lo, t_hi=t_hi,
                span=max(t_hi - t_lo, 1))


def item_features(cand, t, tab):
    '''Features for one candidate item at time t.'''
    ts = tab["item_ts"].get(cand)
    gcount = float(tab["gcount"].get(cand, 0))
    if ts is None:
        return [0.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0, np.nan, np.nan]
    lo45 = np.searchsorted(ts, t - 45 * DAY, side="left")
    hi45 = np.searchsorted(ts, t + 45 * DAY, side="right")
    lo30 = np.searchsorted(ts, t - 30 * DAY, side="left")
    hi30 = np.searchsorted(ts, t + 30 * DAY, side="right")
    share = min(1.0, 60 * DAY / tab["span"])
    k = np.searchsorted(ts, t, side="left")
    gap_b = t - ts[k - 1] if k > 0 else -1
    gap_a = ts[k] - t if k < len(ts) else -1
    st = tab["gstat"].loc[cand] if cand in tab["gstat"].index else None
    return [
        np.log1p(gcount),
        float(hi45 - lo45),
        float(np.exp(-np.abs(ts - t) / (7 * DAY)).sum()),
        float(np.log1p(hi30 - lo30) - np.log1p(gcount * share)),
        float(np.log1p(max(0, t - tab["item_first"][cand]))),
        float(np.log1p(max(0, tab["item_last"][cand] - t))),
        float(np.log1p(gap_b)) if gap_b >= 0 else -1.0,
        float(np.log1p(gap_a)) if gap_a >= 0 else -1.0,
        float(st["mean"]) if st is not None else np.nan,
        float(st["std"]) if st is not None else np.nan,
    ]


def time_diff(pos_items, neg_items, ts, tab):
    out = np.empty((len(pos_items), len(FEATS4)))
    for n in range(len(pos_items)):
        out[n] = (np.asarray(item_features(pos_items[n], ts[n], tab))
                  - np.asarray(item_features(neg_items[n], ts[n], tab)))
    return out




def build_user_seq(history):
    seq = {}
    for u, g in history.groupby("user", sort=False):
        g = g.sort_values("timestamp")
        seq[u] = (g["timestamp"].to_numpy(dtype=np.int64), g["item"].to_numpy())
    return seq


def build_transitions(history):
    pair, out = Counter(), Counter()
    for u, g in history.groupby("user", sort=False):
        g = g.sort_values("timestamp")
        items = g["item"].to_numpy()
        for a, b in zip(items[:-1], items[1:]):
            pair[(a, b)] += 1
            out[a] += 1
    return pair, out


def markov_features(cand, user, t, seq, pair, out):
    ts, items = seq.get(user, (None, None))
    if ts is None:
        return [0.0, 0.0, 0.0, 0.0]
    k = int(np.searchsorted(ts, t, side="left"))
    if k == 0:
        return [0.0, 0.0, 0.0, 0.0]
    recent = items[max(0, k - 5):k]
    counts = [pair.get((it, cand), 0) for it in recent]
    cnt_last = counts[-1]
    denom_last = out.get(recent[-1], 0)
    return [
        float(np.log1p(cnt_last)),
        float(cnt_last / (denom_last + 1.0)),
        float(np.log1p(sum(counts))),
        float(np.log1p(max(counts))),
    ]


def markov_diff(pos_items, neg_items, users, ts, seq, pair, out):
    out_arr = np.empty((len(pos_items), len(MARKOV_COLS)))
    for n in range(len(pos_items)):
        t = int(ts[n])
        u = users[n]
        fp = markov_features(pos_items[n], u, t, seq, pair, out)
        fn = markov_features(neg_items[n], u, t, seq, pair, out)
        out_arr[n] = np.asarray(fp) - np.asarray(fn)
    return out_arr




def markov_bidir_features(cand, user, t, seq, pair, out):
    '''Markov evidence from the items before and after t, for one candidate.'''
    ts, items = seq.get(user, (None, None))
    if ts is None:
        return [0.0] * 14
    k = int(np.searchsorted(ts, t, side="left"))
    prev_items = items[max(0, k - 5):k]
    next_items = items[k:k + 5]
    prev_counts = [pair.get((it, cand), 0) for it in prev_items]
    fwd_counts = [pair.get((cand, it), 0) for it in next_items]
    rev_counts = [pair.get((it, cand), 0) for it in next_items]

    cnt_prev = prev_counts[-1] if len(prev_counts) else 0
    cnt_fwd = fwd_counts[0] if len(fwd_counts) else 0
    cnt_rev = rev_counts[0] if len(rev_counts) else 0
    out_c = out.get(cand, 0)
    prev_item = prev_items[-1] if len(prev_items) else None
    next_item = next_items[0] if len(next_items) else None
    prev_den = out.get(prev_item, 0) if prev_item is not None else 0
    next_den = out.get(next_item, 0) if next_item is not None else 0
    both = cnt_prev + cnt_fwd
    return [
        float(np.log1p(cnt_prev)),
        float(cnt_prev / (prev_den + 1.0)),
        float(np.log1p(sum(prev_counts))),
        float(np.log1p(max(prev_counts) if prev_counts else 0)),
        float(np.log1p(cnt_fwd)),
        float(cnt_fwd / (out_c + 1.0)),
        float(np.log1p(sum(fwd_counts))),
        float(np.log1p(max(fwd_counts) if fwd_counts else 0)),
        float(np.log1p(both)),
        float(min(np.log1p(cnt_prev), np.log1p(cnt_fwd))),
        float(max(np.log1p(cnt_prev), np.log1p(cnt_fwd))),
        float(np.log1p(cnt_rev)),
        float(cnt_rev / (next_den + 1.0)),
        float(np.log1p(out_c)),
    ]


def markov_bidir_diff(pos_items, neg_items, users, ts, seq, pair, out):
    out_arr = np.empty((len(pos_items), len(MARKOV_COLS)))
    for n in range(len(pos_items)):
        t = int(ts[n])
        u = users[n]
        fp = markov_bidir_features(pos_items[n], u, t, seq, pair, out)
        fn = markov_bidir_features(neg_items[n], u, t, seq, pair, out)
        out_arr[n] = np.asarray(fp) - np.asarray(fn)
    return out_arr




def markov_decay_features(cand, user, t, seq, pair, out):
    '''Recency-weighted backward/forward transition counts around t.'''
    ts, items = seq.get(user, (None, None))
    if ts is None:
        return [0.0] * len(DECAY_COLS)
    k = int(np.searchsorted(ts, t, side="left"))
    prev_items = items[max(0, k - 5):k]
    prev_ts = ts[max(0, k - 5):k]
    next_items = items[k:k + 5]
    next_ts = ts[k:k + 5]
    pc = np.array([pair.get((it, cand), 0) for it in prev_items], dtype=float)
    fc = np.array([pair.get((cand, it), 0) for it in next_items], dtype=float)
    po = np.array([out.get(it, 0) for it in prev_items], dtype=float)
    out_c = out.get(cand, 0)
    pgap = np.maximum(0.0, t - prev_ts).astype(float) if len(prev_ts) else np.array([])
    fgap = np.maximum(0.0, next_ts - t).astype(float) if len(next_ts) else np.array([])
    feats = []
    for tau in DECAY_TAUS:
        wp = np.exp(-pgap / (tau * DAY)) if len(pgap) else np.array([])
        wf = np.exp(-fgap / (tau * DAY)) if len(fgap) else np.array([])
        psum = float((pc * wp).sum())
        pmax = float((pc * wp).max()) if len(pc) else 0.0
        pprob = float(((pc / (po + 1.0)) * wp).sum()) if len(pc) else 0.0
        fsum = float((fc * wf).sum())
        fmax = float((fc * wf).max()) if len(fc) else 0.0
        fprob = float(((fc / (out_c + 1.0)) * wf).sum()) if len(fc) else 0.0
        feats += [np.log1p(psum), np.log1p(pmax), pprob,
                  np.log1p(fsum), np.log1p(fmax), fprob]
    return feats


def markov_decay_diff(pos_items, neg_items, users, ts, seq, pair, out):
    out_arr = np.empty((len(pos_items), len(DECAY_COLS)))
    for n in range(len(pos_items)):
        t = int(ts[n])
        u = users[n]
        fp = markov_decay_features(pos_items[n], u, t, seq, pair, out)
        fn = markov_decay_features(neg_items[n], u, t, seq, pair, out)
        out_arr[n] = np.asarray(fp) - np.asarray(fn)
    return out_arr



# --- Task 4: small bidirectional BERT4Rec for extra sequence evidence ------
BERT_LEN = 50
BERT_DIM = 128
BERT_EPOCHS = 50
BERT_BLEND = 0.2
BERT_DAY = 86400.0
BERT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BERT4Rec(nn.Module):
    def __init__(self, n_items, max_len=BERT_LEN, d=BERT_DIM, heads=4, layers=2, drop=0.2):
        super().__init__()
        self.n_items = n_items
        self.item = nn.Embedding(n_items + 2, d, padding_idx=n_items + 1)
        self.pos = nn.Embedding(max_len, d)
        self.time = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=4 * d, dropout=drop,
            activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, n_items)
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, ids, tfeat, pad_mask):
        b, length = ids.shape
        pos = torch.arange(length, device=ids.device).unsqueeze(0).expand(b, length)
        x = self.item(ids) + self.pos(pos) + self.time(tfeat)
        return self.enc(x, src_key_padding_mask=pad_mask)


def fit_bert4(history, seed=SEED, epochs=BERT_EPOCHS):
    """Random-window masked-item training on a history frame."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    users = history["user"].unique()
    items = history["item"].unique()
    u_idx = {u: k for k, u in enumerate(users)}
    i_idx = {it: k for k, it in enumerate(items)}
    n_u, n_i = len(users), len(items)
    hs = history.sort_values(["user", "timestamp"])
    seq_items = [None] * n_u
    seq_ts = [None] * n_u
    for u, g in hs.groupby("user", sort=False):
        uid = u_idx[u]
        seq_items[uid] = g["item"].map(i_idx).to_numpy(np.int64)
        seq_ts[uid] = g["timestamp"].to_numpy(np.int64)
    mask_id, pad_id = n_i, n_i + 1

    def build_batch(user_rows, rng):
        b = len(user_rows)
        ids = np.full((b, BERT_LEN), pad_id, dtype=np.int64)
        labels = np.full((b, BERT_LEN), -100, dtype=np.int64)
        tfeat = np.zeros((b, BERT_LEN, 4), dtype=np.float32)
        for row, ui in enumerate(user_rows):
            it = seq_items[ui]
            ts = seq_ts[ui]
            n = len(it)
            if n == 0:
                continue
            start = 0 if n <= BERT_LEN else int(rng.integers(0, n - BERT_LEN + 1))
            m = min(BERT_LEN, n)
            end = start + m
            seg = it[start:end]
            st = ts[start:end]
            ids[row, :m] = seg
            n_mask = max(1, int(round(0.2 * m)))
            mask_pos = rng.choice(m, size=n_mask, replace=False)
            for pos in mask_pos:
                labels[row, pos] = seg[pos]
                r = rng.random()
                if r < 0.8:
                    ids[row, pos] = mask_id
                elif r < 0.9:
                    ids[row, pos] = int(rng.integers(0, n_i))
                pg = (st[pos] - st[pos - 1]) / BERT_DAY if pos > 0 else 0.0
                ng = (st[pos + 1] - st[pos]) / BERT_DAY if pos < m - 1 else 0.0
                tfeat[row, pos] = [math.log1p(max(0.0, pg)),
                                   math.log1p(max(0.0, ng)),
                                   1.0 if pos > 0 else 0.0,
                                   1.0 if pos < m - 1 else 0.0]
        return (torch.from_numpy(ids).to(BERT_DEVICE),
                torch.from_numpy(labels).to(BERT_DEVICE),
                torch.from_numpy(tfeat).to(BERT_DEVICE))

    model = BERT4Rec(n_i).to(BERT_DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        rng = np.random.default_rng(seed * 10000 + ep)
        order = rng.permutation(n_u)
        for s in range(0, n_u, 256):
            rows = order[s:s + 256]
            ids, labels, tfeat = build_batch(rows, rng)
            pad_mask = (ids == pad_id)
            h = model(ids, tfeat, pad_mask)
            mask = labels.ne(-100)
            loss = F.cross_entropy(model.out(h[mask]), labels[mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    print(f"  BERT4Rec: {n_u:,} users, {n_i:,} items, {epochs} epochs ({time.time() - t0:.0f}s)",
          flush=True)
    return {"model": model.eval(), "u_idx": u_idx, "i_idx": i_idx,
            "seq_items": seq_items, "seq_ts": seq_ts,
            "n_items": n_i, "mask_id": mask_id, "pad_id": pad_id}


@torch.no_grad()
def bert_score_candidates(meta, cands, users, ts, batch=512):
    """Logit of each candidate item at a mask inserted at timestamp t."""
    model = meta["model"]
    mask_id = meta["mask_id"]
    pad_id = meta["pad_id"]
    out = np.full(len(cands), -1e9, dtype=np.float32)
    for s in range(0, len(cands), batch):
        e = min(s + batch, len(cands))
        b = e - s
        ids = np.full((b, BERT_LEN), pad_id, dtype=np.int64)
        tfeat = np.zeros((b, BERT_LEN, 4), dtype=np.float32)
        mask_pos = np.zeros(b, dtype=np.int64)
        target = np.zeros(b, dtype=np.int64)
        ok = np.zeros(b, dtype=bool)
        for row in range(b):
            uid = meta["u_idx"].get(users[s + row])
            ci = meta["i_idx"].get(cands[s + row])
            if uid is None or ci is None:
                continue
            it = meta["seq_items"][uid]
            st = meta["seq_ts"][uid]
            t = int(ts[s + row])
            n = len(it)
            pos = int(np.searchsorted(st, t, side="left"))
            max_left = min(pos, BERT_LEN - 1)
            max_right = min(n - pos, BERT_LEN - 1)
            left = max_left
            right = min(max_right, BERT_LEN - 1 - left)
            if left + right < BERT_LEN - 1:
                left = min(max_left, BERT_LEN - 1 - right)
            seq = np.concatenate([it[pos - left:pos], [mask_id], it[pos:pos + right]])
            m = len(seq)
            ids[row, :m] = seq.astype(np.int64)
            mask_pos[row] = left
            pg = (t - st[pos - 1]) / BERT_DAY if pos > 0 else 0.0
            ng = (st[pos] - t) / BERT_DAY if pos < n else 0.0
            tfeat[row, left] = [math.log1p(max(0.0, pg)),
                                math.log1p(max(0.0, ng)),
                                1.0 if pos > 0 else 0.0,
                                1.0 if pos < n else 0.0]
            target[row] = ci
            ok[row] = True
        pad_mask = torch.from_numpy(ids == pad_id).to(BERT_DEVICE)
        h = model(torch.from_numpy(ids).to(BERT_DEVICE),
                  torch.from_numpy(tfeat).to(BERT_DEVICE), pad_mask)
        logits = model.out(h[torch.arange(b, device=BERT_DEVICE),
                             torch.from_numpy(mask_pos).to(BERT_DEVICE)])
        vals = logits[torch.arange(b, device=BERT_DEVICE),
                      torch.from_numpy(target).to(BERT_DEVICE)].cpu().numpy()
        out[s:e] = np.where(ok, vals, -1e9)
    return out


def bert_score_diff(meta, target_df):
    """score(item1) - score(item2) from the BERT4Rec mask logits."""
    item1 = target_df["item1"].to_numpy()
    item2 = target_df["item2"].to_numpy()
    users = target_df["user"].to_numpy()
    ts = target_df["timestamp"].to_numpy(np.int64)
    cands = np.concatenate([item1, item2])
    use_users = np.concatenate([users, users])
    use_ts = np.concatenate([ts, ts])
    scores = bert_score_candidates(meta, cands, use_users, use_ts)
    n = len(item1)
    return scores[:n] - scores[n:]


# Five disjoint 2% folds; each pair is scored by a model that never saw its fold.
rng4 = np.random.default_rng(SEED)
perm4 = rng4.permutation(len(fit4))
fold_size4 = int(0.02 * len(fit4))
folds4 = [perm4[k * fold_size4:(k + 1) * fold_size4] for k in range(5)]
print(f"5 folds of {fold_size4:,} positives = {5 * fold_size4:,} training pairs")

counts4 = fit4["item"].value_counts()
items4 = counts4.index.to_numpy()
probs4 = counts4.to_numpy(dtype=float) / counts4.sum()
seen4 = fit4.groupby("user")["item"].apply(set).to_dict()

D4_parts, fold_models4 = [], []
t0 = time.time()
for k, idx in enumerate(folds4):
    rng_neg = np.random.default_rng(SEED + 100 + k)
    pos = fit4.iloc[idx].reset_index(drop=True)
    history = fit4.drop(idx).reset_index(drop=True)

    neg = np.empty(len(pos), dtype=object)
    for r, (u, i) in enumerate(zip(pos["user"], pos["item"])):
        s = seen4.get(u, set()) | {i}
        while True:
            cand = items4[rng_neg.choice(len(items4), p=probs4)]
            if cand not in s:
                neg[r] = cand
                break

    tab = build_item_tables(history)
    seq_m = build_user_seq(history)
    pair_m, out_m = build_transitions(history)
    model, u_idx, i_idx = fit_bpr(history, seed=SEED, **BPR4_KW)
    fold_models4.append((model, u_idx, i_idx))

    d_bpr = (bpr_score(model, u_idx, i_idx, pos["user"], pos["item"])
             - bpr_score(model, u_idx, i_idx, pos["user"], neg))
    d_time = time_diff(pos["item"].to_numpy(), neg,
                       pos["timestamp"].to_numpy(dtype=np.int64), tab)
    d_markov = markov_bidir_diff(pos["item"].to_numpy(), neg, pos["user"].to_numpy(),
                           pos["timestamp"].to_numpy(dtype=np.int64),
                           seq_m, pair_m, out_m)
    d_decay = markov_decay_diff(pos["item"].to_numpy(), neg, pos["user"].to_numpy(),
                                pos["timestamp"].to_numpy(dtype=np.int64),
                                seq_m, pair_m, out_m)
    D4_parts.append(np.column_stack([d_bpr, d_time, d_markov, d_decay]))
    print(f"  fold {k}: {len(pos):,} pairs ({time.time() - t0:.0f}s)", flush=True)

D4 = np.nan_to_num(np.vstack(D4_parts), nan=0.0, posinf=0.0, neginf=0.0)
scaler4 = StandardScaler(with_mean=False).fit(D4)
ranker4 = LogisticRegression(max_iter=5000, C=2.0, fit_intercept=False)
ranker4.fit(scaler4.transform(np.vstack([D4, -D4])),
            np.concatenate([np.ones(len(D4)), np.zeros(len(D4))]))
print("ranker coefficients:",
      dict(zip(["bpr"] + FEATS4 + MARKOV_COLS + DECAY_COLS, ranker4.coef_[0].round(3))))

# ---- validation -----------------------------------------------------------
tab4 = build_item_tables(fit4)
seq_val4 = build_user_seq(fit4)
pair_val4, out_val4 = build_transitions(fit4)
F1_val4 = np.array([item_features(i, t, tab4) for i, t in
                    zip(val4["item1"], val4["timestamp"])])
F2_val4 = np.array([item_features(i, t, tab4) for i, t in
                    zip(val4["item2"], val4["timestamp"])])
d_bpr_val4 = np.mean([bpr_diff(m, ui, ii, val4) for m, ui, ii in fold_models4], axis=0)
d_markov_val4 = markov_bidir_diff(val4["item1"].to_numpy(), val4["item2"].to_numpy(),
                            val4["user"].to_numpy(),
                            val4["timestamp"].to_numpy(dtype=np.int64),
                            seq_val4, pair_val4, out_val4)
d_decay_val4 = markov_decay_diff(val4["item1"].to_numpy(), val4["item2"].to_numpy(),
                                 val4["user"].to_numpy(),
                                 val4["timestamp"].to_numpy(dtype=np.int64),
                                 seq_val4, pair_val4, out_val4)
D_val4 = np.nan_to_num(np.column_stack([d_bpr_val4, F1_val4 - F2_val4,
                                         d_markov_val4, d_decay_val4]),
                       nan=0.0, posinf=0.0, neginf=0.0)

score_val4 = ranker4.decision_function(scaler4.transform(D_val4))
val_pred4 = np.where(score_val4 >= 0, val4["item1"], val4["item2"])
acc4 = accuracy(val4["which"], val_pred4)
bpr_acc4 = accuracy(val4["which"],
                    np.where(d_bpr_val4 >= 0, val4["item1"], val4["item2"]))
print(f"task 4 validation: BPR {bpr_acc4:.4f} | time-aware ranker {acc4:.4f}")

# Small BERT4Rec sequence blend.  The ranker remains the main model; BERT gets
# a fixed 0.2 weight on standardized decision scores (selected on seed 67 and
# confirmed on seed 1234).
print("training BERT4Rec for Task 4 validation ...", flush=True)
bert_meta_val4 = fit_bert4(fit4, seed=SEED)
d_bert_val4 = bert_score_diff(bert_meta_val4, val4)
score_val4_z = score_val4 / (np.std(score_val4) + 1e-9)
d_bert_val4_z = d_bert_val4 / (np.std(d_bert_val4) + 1e-9)
score_val4_blend = score_val4_z + BERT_BLEND * d_bert_val4_z
val_pred4_bert = np.where(score_val4_blend >= 0, val4["item1"], val4["item2"])
acc4_bert = accuracy(val4["which"], val_pred4_bert)
print(f"task 4 validation: ranker + BERT blend {acc4_bert:.4f}")


# In[13]:


# ---- final predictions ----------------------------------------------------
# Features use the full training file; the BPR feature is the average of the
# five 98%-history fold models (the same distribution the ranker was trained on).
tab_full4 = build_item_tables(TRAIN[4])
seq_full4 = build_user_seq(TRAIN[4])
pair_full4, out_full4 = build_transitions(TRAIN[4])
F1_test4 = np.array([item_features(i, t, tab_full4) for i, t in
                     zip(TEST[4]["item1"], TEST[4]["timestamp"])])
F2_test4 = np.array([item_features(i, t, tab_full4) for i, t in
                     zip(TEST[4]["item2"], TEST[4]["timestamp"])])
d_bpr_test4 = np.mean([bpr_diff(m, ui, ii, TEST[4]) for m, ui, ii in fold_models4], axis=0)
d_markov_test4 = markov_bidir_diff(TEST[4]["item1"].to_numpy(), TEST[4]["item2"].to_numpy(),
                             TEST[4]["user"].to_numpy(),
                             TEST[4]["timestamp"].to_numpy(dtype=np.int64),
                             seq_full4, pair_full4, out_full4)
d_decay_test4 = markov_decay_diff(TEST[4]["item1"].to_numpy(), TEST[4]["item2"].to_numpy(),
                                  TEST[4]["user"].to_numpy(),
                                  TEST[4]["timestamp"].to_numpy(dtype=np.int64),
                                  seq_full4, pair_full4, out_full4)
D_test4 = np.nan_to_num(np.column_stack([d_bpr_test4, F1_test4 - F2_test4,
                                         d_markov_test4, d_decay_test4]),
                        nan=0.0, posinf=0.0, neginf=0.0)

score4 = ranker4.decision_function(scaler4.transform(D_test4))

print("training BERT4Rec for Task 4 test ...", flush=True)
bert_meta_test4 = fit_bert4(TRAIN[4], seed=SEED)
d_bert_test4 = bert_score_diff(bert_meta_test4, TEST[4])
score4_z = score4 / (np.std(score4) + 1e-9)
d_bert_test4_z = d_bert_test4 / (np.std(d_bert_test4) + 1e-9)
score4_blend = score4_z + BERT_BLEND * d_bert_test4_z
pred4 = np.where(score4_blend >= 0, TEST[4]["item1"].to_numpy(), TEST[4]["item2"].to_numpy())
print(f"test: picked item1 in {np.mean(pred4 == TEST[4]['item1'].to_numpy()):.3f} of rows")
write_predictions(4, pred4)
check_output(4)


# ## Task 5 - Next-item interaction (ordering only)
# 
# One test row per user, no timestamp: given `(item1, item2)`, pick the item the user interacts
# with **next**. Baseline: public **0.7837**.
# 
# **Key structural facts**
# * `task_5_train.csv` is grouped by user; each block is one user's interactions in chronological
#   order, so **row order is the only sequence signal** (timestamps are not available at test time).
# * The test positive is a held-out future interaction: 99.3% of test pairs have both items unseen
#   in the user's history, and only 0.03% match the last training item. The negative is
#   popularity-weighted.
# * Validation therefore holds out each user's last interaction and pairs it with a
#   popularity-weighted unseen item, using the remaining history as the prefix.
# 
# **Final model: full-history BPR + short-term BPR + first-order Markov + SASRec.**
# * 3-seed BPR ensemble on the full binary interaction matrix: **0.8799**.
# * 3-seed BPR ensemble trained only on each user's last 20 interactions: **0.8510** alone, but
#   it captures short-term intent and adds signal on top of the full-history model.
# * First-order Markov chain over consecutive `(last, next)` pairs: **0.6135** alone (30.5%
#   transition coverage), but it corrects a few BPR errors.
# * Popularity correction: subtract `0.15 * standardized log popularity difference`; this
#   debiases against the popularity-weighted negative.
# * SASRec: 2 transformer layers, 64d, causal self-attention, 32 popularity-weighted unseen
#   negatives, 3 epochs. It scores **0.8248** alone and adds a complementary sequence signal.
# * Final blend: `full BPR + 0.3 * recent-20 BPR + 2.0 * Markov-1 - 0.15 * popularity
#   + 0.4 * SASRec` -> **0.8960**.
# 
# The final models are refit on all training rows and written to `predictions/task_5_predictions.csv`.
# 

# In[27]:


D, T = TRAIN[5], TEST[5]
print(D.head(4), "\n")
print(T.head(3), "\n")
print(f"train {len(D):,} rows | {D['user'].nunique():,} users | test {len(T):,} rows")
print(f"mean interactions per user {len(D) / D['user'].nunique():.1f}")

# ordering sanity: first user's block should be contiguous and time-ordered
u0 = D["user"].iloc[0]
block = D[D["user"] == u0]
print(f"\nuser {u0}: {len(block)} rows, timestamps monotonic = {block['timestamp'].is_monotonic_increasing}")


# In[28]:


# --- Task 5: full BPR + recent-history BPR + Markov + SASRec ----------------
# Validation: hold out each user's last interaction, pair it with a
# popularity-weighted unseen item (matches the test construction).
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(8)

T5_KW = dict(factors=128, iterations=200, learning_rate=0.05, regularization=0.01)
T5_SEEDS = (67, 158, 999)
SAS_N_NEG = 32
SAS_MAXLEN = 50
SAS_M = 5
SAS_EPOCHS = 3


def bpr_diff_safe(model, u_idx, i_idx, target_df):
    '''score(item1) - score(item2), with 0 for items absent from the fit frame.'''
    u = target_df["user"].map(u_idx).to_numpy()
    a = target_df["item1"].map(i_idx).to_numpy()
    b = target_df["item2"].map(i_idx).to_numpy()
    s1 = np.zeros(len(target_df))
    s2 = np.zeros(len(target_df))
    ok_u = ~pd.isna(u)
    for arr, out in ((a, s1), (b, s2)):
        ok = ok_u & ~pd.isna(arr)
        if ok.any():
            out[ok] = np.einsum("ij,ij->i", model.user_factors[u[ok].astype(int)],
                                model.item_factors[arr[ok].astype(int)])
    return s1 - s2


def markov_tables(frame):
    '''First-order transition probabilities P(next | last) and each user's last item.'''
    nxt = frame.groupby("user")["item"].shift(-1)
    trans = pd.DataFrame({"cur": frame["item"].to_numpy(), "nxt": nxt.to_numpy()}).dropna()
    counts = trans.groupby(["cur", "nxt"]).size()
    probs = (counts / counts.groupby(level=0).sum()).to_dict()
    last_item = frame.groupby("user")["item"].last()
    return probs, last_item


def markov_diff(probs, last_item, target_df):
    state = target_df["user"].map(last_item).to_numpy()
    m1 = np.array([probs.get((s, c), 0.0) for s, c in zip(state, target_df["item1"])])
    m2 = np.array([probs.get((s, c), 0.0) for s, c in zip(state, target_df["item2"])])
    return m1 - m2


def bpr_ensemble_diffs(fit_df, target_df, seeds=T5_SEEDS, **kwargs):
    diffs = []
    for seed in seeds:
        model, u_idx, i_idx = fit_bpr(fit_df, seed=seed, **kwargs)
        diffs.append(bpr_diff_safe(model, u_idx, i_idx, target_df))
    return np.mean(diffs, axis=0)


class SASRec(nn.Module):
    '''Small causal self-attentive sequence model for next-item ranking.'''
    def __init__(self, n_items, dim=64, maxlen=50, layers=2, heads=4, dropout=0.15):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(maxlen, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.item_emb.weight.data[0].zero_()

    def forward(self, seq):
        b, length = seq.shape
        pos = torch.arange(length, device=seq.device).unsqueeze(0).expand(b, length)
        x = self.dropout(self.item_emb(seq) + self.pos_emb(pos))
        mask = torch.triu(torch.ones(length, length, device=seq.device, dtype=torch.bool),
                          diagonal=1)
        return self.norm(self.encoder(x, mask=mask))


def sasrec_prepare(fit_df, seed=67, n_neg=SAS_N_NEG, maxlen=SAS_MAXLEN, m=SAS_M):
    '''Build next-item samples from the last m positions of each user history.'''
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    item_index = pd.Index(fit_df["item"].unique())
    item_to_idx = {x: i + 1 for i, x in enumerate(item_index)}
    n_items = len(item_index)
    user_seqs = fit_df.groupby("user", sort=False)["item"].agg(list)
    users = user_seqs.index.to_list()
    seqs = [[item_to_idx[x] for x in seq] for seq in user_seqs.to_list()]
    user_pos = {u: i for i, u in enumerate(users)}

    counts = fit_df["item"].value_counts()
    items_arr = counts.index.to_numpy()
    probs = counts.to_numpy(dtype=np.float64) / counts.sum()
    cum = np.cumsum(probs)

    pool_size = max(64, n_neg * 4)
    pool = np.searchsorted(cum, rng.random((len(seqs), pool_size)))
    user_negs = []
    for ui, seq in enumerate(seqs):
        seen = set(seq)
        out = []
        for j in pool[ui]:
            ci = item_to_idx[items_arr[j]]
            if ci not in seen:
                out.append(ci)
                if len(out) == n_neg:
                    break
        while len(out) < n_neg:
            ci = item_to_idx[items_arr[rng.choice(len(items_arr), p=probs)]]
            if ci not in seen:
                out.append(ci)
        user_negs.append(out)

    X, Xlen, Y, N = [], [], [], []
    for ui, seq in enumerate(seqs):
        length = len(seq)
        for t in range(max(1, length - m), length):
            pre = seq[max(0, t - maxlen):t]
            x = np.zeros(maxlen, dtype=np.int32)
            x[:len(pre)] = pre
            X.append(x)
            Xlen.append(len(pre))
            Y.append(seq[t])
            N.append(user_negs[ui])
    return {
        "item_to_idx": item_to_idx,
        "n_items": n_items,
        "seqs": seqs,
        "user_pos": user_pos,
        "X": np.asarray(X, dtype=np.int32),
        "Xlen": np.asarray(Xlen, dtype=np.int32),
        "Y": np.asarray(Y, dtype=np.int32),
        "N": np.asarray(N, dtype=np.int32),
        "maxlen": maxlen,
    }


def sasrec_train(fit_df, seed=67, epochs=SAS_EPOCHS, n_neg=SAS_N_NEG,
                 maxlen=SAS_MAXLEN, m=SAS_M):
    prep = sasrec_prepare(fit_df, seed=seed, n_neg=n_neg, maxlen=maxlen, m=m)
    rng = np.random.default_rng(seed + 1)
    model = SASRec(prep["n_items"], maxlen=maxlen)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    X, Xlen, Y, N = prep["X"], prep["Xlen"], prep["Y"], prep["N"]
    n = len(X)
    print(f"  SASRec: {n:,} samples | {prep['n_items']:,} items")
    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        total = 0.0
        t0 = time.time()
        for a in range(0, n, 512):
            b = min(a + 512, n)
            idx = perm[a:b]
            xb = torch.from_numpy(X[idx]).long()
            lb = torch.from_numpy(Xlen[idx]).long()
            yb = torch.from_numpy(Y[idx]).long()
            nb = torch.from_numpy(N[idx]).long()
            out = model(xb)
            last = out[torch.arange(b - a), lb - 1]
            emb = model.item_emb.weight
            pos = (last * emb[yb]).sum(-1)
            neg = torch.einsum("bd,bkd->bk", last, emb[nb])
            loss = -(F.logsigmoid(pos).mean() + F.logsigmoid(-neg).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * (b - a)
        print(f"  SASRec epoch {epoch}: loss {total / n:.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    return model, prep


def sasrec_score(model, prep, target_df):
    maxlen = prep["maxlen"]
    v_users = target_df["user"].map(prep["user_pos"]).to_numpy()
    if pd.isna(v_users).any():
        raise ValueError("target user missing from SASRec fit frame")
    v_users = v_users.astype(int)
    user_X = np.zeros((len(prep["seqs"]), maxlen), dtype=np.int32)
    user_L = np.zeros(len(prep["seqs"]), dtype=np.int32)
    for ui, seq in enumerate(prep["seqs"]):
        pre = seq[-maxlen:]
        user_X[ui, :len(pre)] = pre
        user_L[ui] = len(pre)
    vX = user_X[v_users]
    vL = user_L[v_users]
    c1 = np.array([prep["item_to_idx"].get(x, 0) for x in target_df["item1"]], dtype=np.int32)
    c2 = np.array([prep["item_to_idx"].get(x, 0) for x in target_df["item2"]], dtype=np.int32)
    s1 = np.zeros(len(target_df), dtype=np.float32)
    s2 = np.zeros(len(target_df), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, len(target_df), 1024):
            b = min(a + 1024, len(target_df))
            out = model(torch.from_numpy(vX[a:b]).long())
            last = out[torch.arange(b - a), torch.from_numpy(vL[a:b]).long() - 1]
            emb = model.item_emb.weight
            s1[a:b] = (last * emb[torch.from_numpy(c1[a:b]).long()]).sum(-1).cpu().numpy()
            s2[a:b] = (last * emb[torch.from_numpy(c2[a:b]).long()]).sum(-1).cpu().numpy()
    return s1 - s2


t0 = time.time()
full_raw5 = bpr_ensemble_diffs(hist5, val5, **T5_KW)
recent5 = hist5.groupby("user", sort=False).tail(20)
rec_raw5 = bpr_ensemble_diffs(recent5, val5, **T5_KW)
mk_probs5, mk_last5 = markov_tables(hist5)
mk_raw5 = markov_diff(mk_probs5, mk_last5, val5)

sas_model5, sas_prep5 = sasrec_train(hist5, seed=67)
sas_raw5 = sasrec_score(sas_model5, sas_prep5, val5)
del sas_model5, sas_prep5

std_full5 = np.std(full_raw5) + 1e-9
std_rec5 = np.std(rec_raw5) + 1e-9
std_mk5 = np.std(mk_raw5) + 1e-9
std_sas5 = np.std(sas_raw5) + 1e-9
pop_counts5 = hist5["item"].value_counts()
pop_raw5 = (np.log1p(val5["item1"].map(pop_counts5).fillna(0.0))
            - np.log1p(val5["item2"].map(pop_counts5).fillna(0.0)))
std_pop5 = np.std(pop_raw5) + 1e-9
score5 = (full_raw5 / std_full5 + 0.3 * rec_raw5 / std_rec5
          + 2.0 * mk_raw5 / std_mk5 - 0.15 * pop_raw5 / std_pop5
          + 0.4 * sas_raw5 / std_sas5)
val_pred5 = np.where(score5 >= 0, val5["item1"].to_numpy(), val5["item2"].to_numpy())

for name, d in [("full BPR 3-seed", full_raw5), ("recent-20 BPR 3-seed", rec_raw5),
                ("Markov-1", mk_raw5), ("SASRec", sas_raw5)]:
    acc = accuracy(val5["which"], np.where(d >= 0, val5["item1"], val5["item2"]))
    print(f"task 5 {name}: {acc:.4f}")
print(f"task 5 blend: {accuracy(val5['which'], val_pred5):.4f} ({time.time() - t0:.0f}s)")
print("  weights: 1.0*full + 0.3*recent-20 + 2.0*Markov - 0.15*popularity + 0.4*SASRec")


# In[29]:


# ---- final predictions ----------------------------------------------------
t0 = time.time()
test_full_raw5 = bpr_ensemble_diffs(TRAIN[5], TEST[5], **T5_KW)
recent_full5 = TRAIN[5].groupby("user", sort=False).tail(20)
test_rec_raw5 = bpr_ensemble_diffs(recent_full5, TEST[5], **T5_KW)
mk_probs_full5, mk_last_full5 = markov_tables(TRAIN[5])
test_mk_raw5 = markov_diff(mk_probs_full5, mk_last_full5, TEST[5])
pop_counts_full5 = TRAIN[5]["item"].value_counts()
test_pop_raw5 = (np.log1p(TEST[5]["item1"].map(pop_counts_full5).fillna(0.0))
                 - np.log1p(TEST[5]["item2"].map(pop_counts_full5).fillna(0.0)))

sas_model_full5, sas_prep_full5 = sasrec_train(TRAIN[5], seed=67)
test_sas_raw5 = sasrec_score(sas_model_full5, sas_prep_full5, TEST[5])
del sas_model_full5, sas_prep_full5

test_score5 = (test_full_raw5 / std_full5 + 0.3 * test_rec_raw5 / std_rec5
               + 2.0 * test_mk_raw5 / std_mk5
               - 0.15 * test_pop_raw5 / std_pop5
               + 0.4 * test_sas_raw5 / std_sas5)
pred5 = np.where(test_score5 >= 0, TEST[5]["item1"].to_numpy(), TEST[5]["item2"].to_numpy())
print(f"test: picked item1 in {np.mean(pred5 == TEST[5]['item1'].to_numpy()):.3f} of rows "
      f"({time.time() - t0:.0f}s)")
write_predictions(5, pred5)
check_output(5)


# ## Task 6 - Time-delta prediction
# 
# Predict how long until the user's next interaction, i.e. `next_timestamp - last_timestamp`.
# Baseline: **13,563,799** public / **13,481,806** private. Deltas are extremely heavy-tailed
# (median ~1.1M, 99th percentile ~72M), and the boundary gap is much larger than a typical gap,
# so the raw user median is biased low.
# 
# **Final model: item-timeline features + MAE-trained XGBoost.**
# 
# The shrunk recent-gap model from the previous version is kept as a feature:
# 
# * Base: global mean gap (~5.86M).
# * User signal: median of the user's last 10 gaps, shrunk toward the base with prior strength 20.
# * Item signal: median gap before interactions with the target item, weight 0.10.
# 
# On top of that, add item-timeline and user-timeline features relative to the user's last known
# timestamp `t_last`:
# 
# * fraction of item interactions after `t_last`;
# * counts in the 30 / 90 / 365 days after `t_last`;
# * item age at `t_last`, and first/last/median item event relative to `t_last`;
# * quantiles / mean / max of the item-event gaps after `t_last`;
# * item activity before `t_last`, mean gap between item events;
# * user gap medians/means (last 1/3/10), activity counts, history span, time to the end of the
#   known history.
# 
# The target is `log1p(delta)` with XGBoost `reg:absoluteerror`, so exponentiation gives a
# conditional median. Five-fold CV selects the config; the final model is refit on all boundary
# examples.
# 
# Validation:
# 
# | model | MAE |
# |---|---:|
# | all-history median | 12,052,136 |
# | shrunk recent-gap model | 9,988,739 |
# | **item-timeline GBDT** | **7,055,194** (5-fold CV) |
# 
# The gain is from item timing: dropping all item-timeline features raises CV MAE to 9,349,574.
# The final model writes `predictions/task_6_predictions.csv`.
# 

# In[30]:


D, T = TRAIN[6], TEST[6]
print(D.head(3), "\n")
print(T.head(3), "\n")
print(f"train {len(D):,} rows | {D['user'].nunique():,} users | test {len(T):,} rows")
print(f"mean interactions per user {len(D) / D['user'].nunique():.1f}")


# In[31]:


# --- Task 6: recent-gap median shrunk toward the global mean ---------------
# The target is the next boundary gap, which is much larger than a typical gap.
# A user's all-history median is therefore biased low; shrink it toward the global
# mean and add a small item-timing adjustment.
def fit_delta_model(frame):
    """Fit task 6 statistics on a history frame (no target interaction)."""
    gap = frame.groupby("user")["timestamp"].diff().dropna()
    gap_users = frame.loc[gap.index, "user"]
    by_user = gap.groupby(gap_users)

    recent = gap.groupby(gap_users).tail(10)
    recent_users = frame.loc[recent.index, "user"]

    item_rows = frame.assign(
        gap_before=frame.groupby("user")["timestamp"].diff()
    ).dropna(subset=["gap_before"])

    return {
        "global_mean": float(gap.mean()),
        "recent_median": recent.groupby(recent_users).median(),
        "n_gaps": by_user.size(),
        "last_gap_median": float(by_user.last().median()),
        "item_median": item_rows.groupby("item")["gap_before"].median(),
    }


def predict_delta(model, target, k=20, item_weight=0.10):
    """Shrink each user's recent median toward the global mean, plus item timing."""
    base = model["global_mean"]
    n = target["user"].map(model["n_gaps"]).fillna(0)
    user_stat = target["user"].map(model["recent_median"]).fillna(base)
    item_stat = target["item"].map(model["item_median"]).fillna(model["last_gap_median"])
    return np.maximum(((n * user_stat + k * base) / (n + k) + item_weight * (item_stat - base)).to_numpy(), 0.0)


delta_model = fit_delta_model(hist6)
val_pred6 = predict_delta(delta_model, val6)
print(f"task 6 validation MAE: {mae(val6['delta'], val_pred6):,.0f}")

# Baseline comparison: all-history per-user median.
gap6 = hist6.groupby("user")["timestamp"].diff().dropna()
baseline_median6 = gap6.groupby(hist6.loc[gap6.index, "user"]).median()
baseline_pred6 = val6["user"].map(baseline_median6).fillna(float(gap6.median())).to_numpy()
print(f"  all-history median baseline MAE: {mae(val6['delta'], baseline_pred6):,.0f}")


# ### Item-timeline GBDT
# 
# The item timeline is more informative than the user's recent gap alone. For each target item,
# the features describe when that item is active relative to the user's last known interaction.
# The validation item timeline is built from `hist6` only, so none of the held-out last rows leak
# into the features. The test item timeline is built from the full training file.
# 

# In[32]:


# --- Task 6: item-timeline feature builder --------------------------------
T6_DAY = 86400.0


def t6_user_features(history, t_end):
    """Per-user gap and activity features from the known history."""
    gap = history.groupby("user")["timestamp"].diff().dropna()
    gu = history.loc[gap.index, "user"]
    g = gap.groupby(gu)
    u = pd.DataFrame({
        "u_gap_count": g.size(),
        "u_gap_median": g.median(),
        "u_gap_mean": g.mean(),
        "u_gap_std": g.std(),
        "u_gap_last": g.last(),
        "u_log_gap_mean": np.log1p(gap).groupby(gu).mean(),
    })
    u["u_gap_last3_median"] = gap.groupby(gu).apply(lambda s: s.tail(3).median())
    u["u_gap_last10_median"] = gap.groupby(gu).apply(lambda s: s.tail(10).median())
    u["u_gap_last3_mean"] = gap.groupby(gu).apply(lambda s: s.tail(3).mean())
    u["u_gap_last10_mean"] = gap.groupby(gu).apply(lambda s: s.tail(10).mean())
    t = history.groupby("user")["timestamp"].agg(["min", "max", "count"])
    u = u.join(t)
    u["u_span_days"] = (u["max"] - u["min"]) / T6_DAY
    u["u_end_rel_days"] = (t_end - u["max"]) / T6_DAY

    def recent_count(d, days):
        return int((d["timestamp"] > d["timestamp"].max() - days * T6_DAY).sum())

    u["u_cnt_30d"] = history.groupby("user").apply(lambda d: recent_count(d, 30))
    u["u_cnt_90d"] = history.groupby("user").apply(lambda d: recent_count(d, 90))
    u["u_recent_rate_30d"] = u["u_cnt_30d"] / u["count"]
    u["u_recent_rate_90d"] = u["u_cnt_90d"] / u["count"]
    return u


def t6_item_timeline(ts, t_last):
    """Item-timeline features relative to the user's last known timestamp."""
    n = len(ts)
    out = {
        "item_n": n,
        "item_age_days": np.nan,
        "item_first_rel_days": np.nan,
        "item_last_rel_days": np.nan,
        "item_median_rel_days": np.nan,
        "item_frac_after": np.nan,
        "item_n_after": 0,
        "item_after_min_days": np.nan,
        "item_after_q25_days": np.nan,
        "item_after_q50_days": np.nan,
        "item_after_q75_days": np.nan,
        "item_after_mean_days": np.nan,
        "item_after_max_days": np.nan,
        "item_cnt_after_30d": 0,
        "item_cnt_after_90d": 0,
        "item_cnt_after_365d": 0,
        "item_cnt_before_30d": 0,
        "item_cnt_before_90d": 0,
        "item_mean_gap_days": np.nan,
    }
    if n == 0:
        return out
    ts = np.asarray(ts, dtype=np.int64)
    out["item_age_days"] = (t_last - ts[0]) / T6_DAY
    out["item_first_rel_days"] = (ts[0] - t_last) / T6_DAY
    out["item_last_rel_days"] = (ts[-1] - t_last) / T6_DAY
    out["item_median_rel_days"] = (np.median(ts) - t_last) / T6_DAY
    out["item_mean_gap_days"] = (np.diff(ts).mean() / T6_DAY) if n > 1 else np.nan
    after_idx = int(np.searchsorted(ts, t_last, side="right"))
    after = ts[after_idx:]
    out["item_n_after"] = len(after)
    out["item_frac_after"] = len(after) / n
    if len(after):
        diffs = after - t_last
        out["item_after_min_days"] = diffs.min() / T6_DAY
        out["item_after_q25_days"] = np.quantile(diffs, 0.25) / T6_DAY
        out["item_after_q50_days"] = np.quantile(diffs, 0.50) / T6_DAY
        out["item_after_q75_days"] = np.quantile(diffs, 0.75) / T6_DAY
        out["item_after_mean_days"] = diffs.mean() / T6_DAY
        out["item_after_max_days"] = diffs.max() / T6_DAY
    for days, name in [(30, "30d"), (90, "90d"), (365, "365d")]:
        out[f"item_cnt_after_{name}"] = int(
            np.searchsorted(ts, t_last + days * T6_DAY, side="right") - after_idx
        )
    before_idx = int(np.searchsorted(ts, t_last, side="left"))
    for days, name in [(30, "30d"), (90, "90d")]:
        start = int(np.searchsorted(ts, t_last - days * T6_DAY, side="left"))
        out[f"item_cnt_before_{name}"] = before_idx - start
    return out


def t6_build_features(target, history, t_end, item_ts):
    """Build the Task 6 feature frame and the current-model prediction."""
    dm = fit_delta_model(history)
    base = dm["global_mean"]
    n = target["user"].map(dm["n_gaps"]).fillna(0)
    user_stat = target["user"].map(dm["recent_median"]).fillna(base)
    item_stat = target["item"].map(dm["item_median"]).fillna(dm["last_gap_median"])
    current = np.maximum(((n * user_stat + 20 * base) / (n + 20)
                          + 0.10 * (item_stat - base)).to_numpy(), 0.0)
    uf = t6_user_features(history, t_end)
    last_ts = history.groupby("user")["timestamp"].last()
    rows = []
    for r, (u, i) in enumerate(zip(target["user"].to_numpy(), target["item"].to_numpy())):
        ts = item_ts.get(i)
        if ts is None:
            ts = np.array([], dtype=np.int64)
        tl = last_ts.loc[u]
        feats = {
            "base": base,
            "user_stat": user_stat.iloc[r],
            "item_stat": item_stat.iloc[r],
            "n_gaps": n.iloc[r],
            "current_pred": current[r],
            "last_gap_median": dm["last_gap_median"],
            "t_end_rel_days": (t_end - tl) / T6_DAY,
        }
        feats.update(t6_item_timeline(ts, tl))
        for col in uf.columns:
            feats[col] = uf.loc[u, col] if u in uf.index else np.nan
        rows.append(feats)
    return pd.DataFrame(rows), current


T6_END_HIST = int(hist6["timestamp"].max())
T6_END_FULL = int(TRAIN[6]["timestamp"].max())
T6_ITEM_TS_HIST = {i: np.sort(g["timestamp"].to_numpy(np.int64))
                   for i, g in hist6.groupby("item")}
T6_ITEM_TS_FULL = {i: np.sort(g["timestamp"].to_numpy(np.int64))
                   for i, g in TRAIN[6].groupby("item")}

print("building task 6 validation features ...", flush=True)
t0 = time.time()
X6_val, current6_val = t6_build_features(val6, hist6, T6_END_HIST, T6_ITEM_TS_HIST)
print(f"validation features {X6_val.shape} ({time.time() - t0:.0f}s)", flush=True)

print("building task 6 test features ...", flush=True)
t0 = time.time()
X6_test, current6_test = t6_build_features(TEST[6], TRAIN[6], T6_END_FULL,
                                           T6_ITEM_TS_FULL)
print(f"test features {X6_test.shape} ({time.time() - t0:.0f}s)", flush=True)
print(f"current model validation MAE: "
      f"{np.mean(np.abs(val6['delta'].to_numpy(float) - current6_val)):,.0f}")


# In[33]:


# --- Train the Task 6 item-timeline GBDT -----------------------------------
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

T6_FIXED = dict(subsample=0.8, colsample_bytree=0.8, min_child_weight=50,
                reg_lambda=5.0, tree_method="hist", n_jobs=-1,
                random_state=SEED)
T6_CONFIGS = [(4, 500, 0.03), (5, 700, 0.02)]

y6 = val6["delta"].to_numpy(dtype=float)
kf6 = KFold(n_splits=5, shuffle=True, random_state=SEED)
best_mae6, best_cfg6 = 1e9, None
for depth, trees, lr in T6_CONFIGS:
    t0 = time.time()
    oof6 = np.zeros(len(y6))
    for tr, va in kf6.split(X6_val):
        m = XGBRegressor(n_estimators=trees, max_depth=depth, learning_rate=lr,
                         objective="reg:absoluteerror", **T6_FIXED)
        m.fit(X6_val.iloc[tr], np.log1p(y6[tr]))
        oof6[va] = np.expm1(m.predict(X6_val.iloc[va]))
    mae = float(np.mean(np.abs(y6 - np.clip(oof6, 0, None))))
    print(f"depth={depth} trees={trees} lr={lr}: CV MAE {mae:,.0f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    if mae < best_mae6:
        best_mae6, best_cfg6 = mae, (depth, trees, lr)

print(f"-> using item-timeline GBDT (depth={best_cfg6[0]}, trees={best_cfg6[1]}, "
      f"lr={best_cfg6[2]}) CV MAE {best_mae6:,.0f}")
print(f"current model validation MAE: "
      f"{np.mean(np.abs(y6 - current6_val)):,.0f}")

final6 = XGBRegressor(n_estimators=best_cfg6[1], max_depth=best_cfg6[0],
                      learning_rate=best_cfg6[2], objective="reg:absoluteerror",
                      **T6_FIXED)
final6.fit(X6_val, np.log1p(y6))
pred6 = np.clip(np.expm1(final6.predict(X6_test)), 0, None)
print("first predictions:", pred6[:5].round(0))
write_predictions(6, pred6)
check_output(6)


# ## Submission checklist
# 
# * [ ] `task_1_predictions.csv` ... `task_6_predictions.csv` (at least three tasks; best three count)
# * [ ] `assignment1.py` - working code with clearly documented task sections
# * [ ] `writeup.txt` - a few sentences per completed task
# * [ ] Format check passes for every file you submit

# In[34]:


for t in range(1, 7):
    path = OUT_DIR / f"task_{t}_predictions.csv"
    print(f"task {t}: {'present' if path.exists() else 'MISSING'}")
    if path.exists():
        check_output(t)

print("\nReminders: submit assignment1.py, writeup.txt and the prediction CSVs.")

# Copy the generated predictions to the submission filenames in the repo root.
import shutil

for t in range(1, 7):
    shutil.copyfile(OUT_DIR / f"task_{t}_predictions.csv", f"task_{t}_predictions.csv")

print("Copied predictions/task_*_predictions.csv to the repo root.")
