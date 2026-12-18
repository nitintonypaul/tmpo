"""Program 2: load reward_gb.joblib and predict next-session accuracy. Edit the numbers below and press Run."""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import joblib
import numpy as np

MODEL_FILE = r"./model/terminal_reward.joblib"

# ---------------- sample inputs ----------------
W = 30.0               # active minutes in the session
E = 8                  # mistakes
N = 40                 # questions attempted
prev_acc = 0.70        # accuracy of previous session   (use np.nan for a first session)
hist_mean_prev = 0.68  # mean accuracy of earlier sessions (use np.nan for a first session)
# ----------------------------------------------------

d = joblib.load(MODEL_FILE)
x = np.array([[W, E, N, prev_acc, hist_mean_prev]], dtype=float)   # order must match d["features"]
print("features:", d["features"])
print(f"predicted next-session accuracy = {d['model'].predict(x)[0]:.3f}")