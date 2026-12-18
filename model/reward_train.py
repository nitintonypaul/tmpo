"""
TMPO reward model, TRAINING program (program 1).

Reads EdNet KT1 + questions.csv, builds sessions, adds student-history features,
trains a gradient-boosting model that predicts next-session accuracy, and saves it to MODEL_FILE.
Program 2 only needs to load that file (joblib.load) and call .predict.

Feature order matters: pass inputs to model.predict in exactly the order of "features".
    W = active minutes, E = mistakes, N = questions attempted,
    prev_acc = accuracy of previous session, hist_mean_prev = mean accuracy of all earlier sessions
    (NaN is allowed for a student's first session).
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import glob
import itertools

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

# ---------------- settings ----------------
KT1_DIR = r"C:\Users\nitin\Downloads\KT1"                                        
QUESTIONS_CSV = r"C:\Users\nitin\Downloads\EdNet-Contents\contents\questions.csv"
MODEL_FILE = r"terminal_reward.joblib"
MAX_USERS = 5000          # students sampled (None = all, which is slower, would be used for final training)
SESSION_GAP_MIN = 30      # gap that ends a session
BREAK_MIN = 2             # unused
ELAPSED_CAP_MIN = 5       # cap on time spent per question
MIN_Q = 10                # minimum questions per session
MAX_GAP_DAYS = 7          # next session must start within this many days
SEED = 0
LEARNING_RATE = 0.1
MAX_LEAF_NODES = 63
GRID = dict(min_samples_leaf=[20, 100], l2_regularization=[0.0, 1.0])
# -------------------------------------------------------

FEATURES = ["W", "E", "N", "prev_acc", "hist_mean_prev"]
MS_PER_MIN = 60_000.0
# Idea kept for later: add "n_prev" (earlier sessions in the same subject = experience), about +2% R^2

def load_questions(path):
    q = pd.read_csv(path, usecols=["question_id", "correct_answer"])
    return q.set_index("question_id")["correct_answer"]


def load_users(kt1_dir, correct_map, max_users, seed):
    files = sorted(glob.glob(os.path.join(kt1_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV files found in {kt1_dir}")
    rng = np.random.default_rng(seed)
    if max_users and len(files) > max_users:
        files = list(rng.choice(files, size=max_users, replace=False))
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df["user_id"] = os.path.splitext(os.path.basename(f))[0]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["user_answer"])
    df["correct_answer"] = df["question_id"].map(correct_map)
    df = df.dropna(subset=["correct_answer"])
    df["correct"] = (df["user_answer"] == df["correct_answer"]).astype(np.int8)
    return df[["user_id", "timestamp", "elapsed_time", "correct"]]


def build_sessions(df, session_gap_min, elapsed_cap_min, min_q):
    """One row per session: W (active minutes), E (errors), N (questions), accuracy."""
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    df["el"] = df["elapsed_time"].clip(lower=0, upper=elapsed_cap_min * MS_PER_MIN)
    step = df.groupby("user_id", sort=False)["timestamp"].diff()
    new_sess = step.isna() | (step > session_gap_min * MS_PER_MIN)
    df["sess"] = new_sess.groupby(df["user_id"]).cumsum()
    s = df.groupby(["user_id", "sess"], sort=False).agg(
        start=("timestamp", "min"),
        N=("correct", "size"),
        E=("correct", lambda x: int((x == 0).sum())),
        W_ms=("el", "sum"),
    ).reset_index()
    s["W"] = s["W_ms"] / MS_PER_MIN
    s["acc"] = 1.0 - s["E"] / s["N"]
    return s[s["N"] >= min_q].copy()


def add_history_and_target(s, max_gap_days):
    """prev_acc / hist_mean_prev from EARLIER sessions only; target = accuracy of the NEXT session."""
    s = s.sort_values(["user_id", "start"]).reset_index(drop=True)
    g = s.groupby("user_id", sort=False)
    s["prev_acc"] = g["acc"].shift(1)
    n_prev = g.cumcount()
    s["hist_mean_prev"] = (g["acc"].cumsum() - s["acc"]) / n_prev.replace(0, np.nan)
    nxt_ok = (g["start"].shift(-1) - s["start"]) <= max_gap_days * 86_400_000
    s["target"] = g["acc"].shift(-1).where(nxt_ok)
    return s.dropna(subset=["target"]).reset_index(drop=True)


def split_by_user(users, seed, fracs=(0.7, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    u = np.array(sorted(set(users)))
    rng.shuffle(u)
    a, b = int(fracs[0] * len(u)), int((fracs[0] + fracs[1]) * len(u))
    return set(u[:a]), set(u[a:b]), set(u[b:])


def fit_gb(Xtr, ytr, Xva, yva):
    """Small search over min_samples_leaf and l2, scored on the validation students."""
    best, best_m = np.inf, None
    for msl, l2 in itertools.product(*GRID.values()):
        m = HistGradientBoostingRegressor(
            learning_rate=LEARNING_RATE, max_leaf_nodes=MAX_LEAF_NODES, min_samples_leaf=msl,
            l2_regularization=l2, max_iter=1000, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=30, random_state=SEED)
        m.fit(Xtr, ytr)
        v = float(np.mean((yva - m.predict(Xva)) ** 2))
        if v < best:
            best, best_m = v, m
    return best_m


def main():
    cmap = load_questions(QUESTIONS_CSV)
    df = load_users(KT1_DIR, cmap, MAX_USERS, SEED)
    s = add_history_and_target(build_sessions(df, SESSION_GAP_MIN, ELAPSED_CAP_MIN, MIN_Q), MAX_GAP_DAYS)

    uid = s["user_id"].astype(str)
    tr_u, va_u, te_u = split_by_user(uid, SEED)
    tr, va, te = (s[uid.isin(u)] for u in (tr_u, va_u, te_u))
    print(f"sessions train/val/test: {len(tr)}/{len(va)}/{len(te)}")

    model = fit_gb(tr[FEATURES].to_numpy(float), tr["target"].to_numpy(),
                   va[FEATURES].to_numpy(float), va["target"].to_numpy())
    r2 = r2_score(te["target"], model.predict(te[FEATURES].to_numpy(float)))
    print(f"test R2 = {r2:.3f}  (min_samples_leaf={model.min_samples_leaf}, "
          f"l2={model.l2_regularization}, trees={model.n_iter_})")

    joblib.dump({"model": model, "features": FEATURES, "test_r2": float(r2)}, MODEL_FILE)
    print(f"saved -> {os.path.abspath(MODEL_FILE)}")


if __name__ == "__main__":
    main()