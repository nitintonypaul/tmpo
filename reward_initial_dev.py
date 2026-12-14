"""
Run:
    python ednet_reward_nn.py --kt1 data/KT1 --questions data/contents/questions.csv --max-users 5000 --out out

Dataset license: CC BY-NC 4.0. Cite: Choi et al., "EdNet: A Large-Scale Hierarchical Dataset in Education" (2020).
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

MS_PER_MIN = 60_000.0


# data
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


# sessions
def build_sessions(df, session_gap_min, break_min, elapsed_cap_min, min_q):
    """One row per session: W (active minutes), E (errors), N, break stats, accuracy."""
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    cap_ms = elapsed_cap_min * MS_PER_MIN
    df["el"] = df["elapsed_time"].clip(lower=0, upper=cap_ms)
    g = df.groupby("user_id", sort=False)
    prev_ts = g["timestamp"].shift(1)
    prev_el = g["el"].shift(1)
    df["step"] = df["timestamp"] - prev_ts                      # time between question starts
    df["idle"] = (df["step"] - prev_el).clip(lower=0)           # time not spent on a question
    new_sess = df["step"].isna() | (df["step"] > session_gap_min * MS_PER_MIN)
    df["sess"] = new_sess.groupby(df["user_id"]).cumsum()
    df["is_break"] = ((df["idle"] > break_min * MS_PER_MIN) & ~new_sess).astype(np.int8)
    df["break_len"] = np.where(df["is_break"] == 1, df["idle"], 0.0)

    s = df.groupby(["user_id", "sess"], sort=False).agg(
        start=("timestamp", "min"),
        N=("correct", "size"),
        E=("correct", lambda x: int((x == 0).sum())),
        W_ms=("el", "sum"),
        n_breaks=("is_break", "sum"),
        break_ms=("break_len", "sum"),
    ).reset_index()
    s["W"] = s["W_ms"] / MS_PER_MIN
    s["acc"] = 1.0 - s["E"] / s["N"]
    s["mean_break"] = np.where(s["n_breaks"] > 0, s["break_ms"] / MS_PER_MIN / s["n_breaks"].clip(lower=1), 0.0)
    s = s[s["N"] >= min_q].copy()
    return s


def add_target(s, max_gap_days):
    """Target = accuracy of the same student's NEXT session (starts within max_gap_days)."""
    s = s.sort_values(["user_id", "start"]).reset_index(drop=True)
    g = s.groupby("user_id", sort=False)
    nxt_acc = g["acc"].shift(-1)
    nxt_start = g["start"].shift(-1)
    ok = (nxt_start - s["start"]) <= max_gap_days * 86_400_000
    s["target"] = nxt_acc.where(ok)
    return s.dropna(subset=["target"]).reset_index(drop=True)


# models
FEATURES = {
    "core": ["W", "E"],                                        # what the DP can supply
    "full": ["W", "E", "N", "n_breaks", "mean_break"],
}


def split_by_user(users, seed, fracs=(0.7, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    u = np.array(sorted(set(users)))
    rng.shuffle(u)
    a, b = int(fracs[0] * len(u)), int((fracs[0] + fracs[1]) * len(u))
    return set(u[:a]), set(u[a:b]), set(u[b:])


def metrics(y, p):
    err = y - p
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}


def fit_linear(Xtr, ytr, Xte):
    A = np.c_[np.ones(len(Xtr)), Xtr]
    w, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.c_[np.ones(len(Xte)), Xte] @ w


class MLP(nn.Module):
    def __init__(self, d, h1=32, h2=16, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xva, yva, seed, epochs=300, patience=20, lr=1e-3, wd=1e-4, bs=256):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    ym, ys = ytr.mean(), ytr.std() + 1e-8
    tx = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32)
    Xt, yt = tx(Xtr), torch.tensor((ytr - ym) / ys, dtype=torch.float32)
    Xv, yv = tx(Xva), torch.tensor((yva - ym) / ys, dtype=torch.float32)
    model = MLP(Xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.HuberLoss()
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(Xv), yv).item()
            t = loss_fn(model(Xt), yt).item()
        hist.append((t, v))
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(X):
        with torch.no_grad():
            return model(tx(X)).numpy() * ys + ym
    return model, predict, dict(mu=mu, sd=sd, ym=ym, ys=ys), hist


# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kt1", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--max-users", type=int, default=5000)
    ap.add_argument("--session-gap-min", type=float, default=30)
    ap.add_argument("--break-min", type=float, default=2)
    ap.add_argument("--elapsed-cap-min", type=float, default=5)
    ap.add_argument("--min-q", type=int, default=10)
    ap.add_argument("--max-gap-days", type=float, default=7)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cmap = load_questions(a.questions)
    df = load_users(a.kt1, cmap, a.max_users, a.seed)
    sess = add_target(build_sessions(df, a.session_gap_min, a.break_min, a.elapsed_cap_min, a.min_q), a.max_gap_days)
    sess.to_csv(os.path.join(a.out, "sessions.csv"), index=False)

    tr_u, va_u, te_u = split_by_user(sess["user_id"], a.seed)
    tr, va, te = (sess[sess["user_id"].isin(s)] for s in (tr_u, va_u, te_u))
    print(f"sessions with target: {len(sess)} | users: train {len(tr_u)} val {len(va_u)} test {len(te_u)} "
          f"| rows: {len(tr)}/{len(va)}/{len(te)}")
    yte = te["target"].to_numpy()
    results = {}

    results["baseline_mean"] = metrics(yte, np.full_like(yte, tr["target"].mean()))
    results["baseline_own_accuracy"] = metrics(
        yte, fit_linear(tr[["acc"]].to_numpy(), tr["target"].to_numpy(), te[["acc"]].to_numpy()))

    preds = {}
    for name, cols in FEATURES.items():
        Xtr, Xva, Xte = (d[cols].to_numpy(float) for d in (tr, va, te))
        results[f"linear_{name}"] = metrics(yte, fit_linear(Xtr, tr["target"].to_numpy(), Xte))
        model, predict, scaler, hist = train_mlp(Xtr, tr["target"].to_numpy(), Xva, va["target"].to_numpy(), a.seed)
        preds[name] = predict(Xte)
        results[f"mlp_{name}"] = metrics(yte, preds[name])
        torch.save({"state": model.state_dict(), "features": cols,
                    "scaler": {k: np.asarray(v).tolist() for k, v in scaler.items()}},
                   os.path.join(a.out, f"reward_mlp_{name}.pt"))

    print(json.dumps(results, indent=2))
    json.dump({"args": vars(a), "results": results}, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, name in enumerate(FEATURES):
        ax[i].scatter(yte, preds[name], s=4, alpha=0.25)
        ax[i].plot([0, 1], [0, 1], "k--", lw=1)
        ax[i].set(xlabel="actual next-session accuracy", ylabel="predicted",
                  title=f"MLP ({name}: {', '.join(FEATURES[name])})  R2={results[f'mlp_{name}']['R2']:.3f}")
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "pred_vs_actual.png"), dpi=150)


if __name__ == "__main__":
    main()
