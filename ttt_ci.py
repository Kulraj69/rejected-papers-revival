"""Row 4c: tic-tac-toe concept probes, seed variance and an input-space control.

Question from row 4: the paper claims concepts emerge in the hidden layer under
weak (outcome-only) supervision. Row 4 reported single-run probe accuracies.
Here: 6 seeds, probe accuracy per concept with bootstrap CIs, plus a control
probe on the raw 27-dim input encoding, so the hidden-layer gain is measured
against what is linearly decodable without the network at all.
Honest limit: one architecture, one label scheme, 70/30 split.
"""
import numpy as np, json
from functools import lru_cache

WIN = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(b):
    for a, c, d in WIN:
        if b[a] != 0 and b[a] == b[c] == b[d]:
            return b[a]
    return 0


@lru_cache(maxsize=None)
def outcome(bt, player):
    b = list(bt); w = winner(b)
    if w:
        return 1 if w == player else -1
    if 0 not in b:
        return 0
    return max(-outcome(tuple(b[:i] + [player] + b[i + 1:]), -player) for i in range(9) if b[i] == 0)


def concepts(b, player):
    def imm_win(pl):
        for i in range(9):
            if b[i] == 0 and winner(b[:i] + [pl] + b[i + 1:]) == pl:
                return 1
        return 0
    return imm_win(player), imm_win(-player), (1 if b[4] == player else 0), (1 if sum(1 for v in b if v != 0) >= 5 else 0)


states = set()


def gen(bt, player):
    b = list(bt)
    if winner(b) or 0 not in b:
        return
    states.add((bt, player))
    for i in range(9):
        if b[i] == 0:
            gen(tuple(b[:i] + [player] + b[i + 1:]), -player)


gen((0,) * 9, 1)
states = sorted(states)
X = np.zeros((len(states), 27)); y = np.zeros(len(states), int); C = np.zeros((len(states), 4), int)
for j, (bt, player) in enumerate(states):
    for i, v in enumerate(bt):
        X[j, i * 3 + (0 if v == player else (1 if v == -player else 2))] = 1
    y[j] = outcome(bt, player) + 1
    C[j] = list(concepts(list(bt), player))


def train_net(seed):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(states))
    ntr = int(0.7 * len(states))
    tr, te = idx[:ntr], idx[ntr:]
    W1 = rng.randn(27, 128) * np.sqrt(2 / 27); b1 = np.zeros(128)
    W2 = rng.randn(128, 3) * np.sqrt(2 / 128); b2 = np.zeros(3)
    for ep in range(60):
        for i in range(0, ntr, 64):
            j = tr[i:i + 64]
            xb, yb = X[j], y[j]
            h = np.maximum(0, xb @ W1 + b1)
            s = h @ W2 + b2; s -= s.max(1, keepdims=True)
            e = np.exp(s); p = e / e.sum(1, keepdims=True)
            oh = np.zeros_like(p); oh[np.arange(len(yb)), yb] = 1
            ds = (p - oh) / len(yb)
            gW2, gb2 = h.T @ ds, ds.sum(0)
            dh = ds @ W2.T; dh[h <= 0] = 0
            W1 -= 0.05 * (xb.T @ dh); b1 -= 0.05 * dh.sum(0)
            W2 -= 0.05 * gW2; b2 -= 0.05 * gb2
    Htr = np.maximum(0, X[tr] @ W1 + b1)
    Hte = np.maximum(0, X[te] @ W1 + b1)
    return tr, te, Htr, Hte


def logreg_probe(A, t, l2=1e-2, iters=300, lr=0.5):
    mu, sd = A.mean(0), A.std(0) + 1e-8
    A = (A - mu) / sd
    A = np.hstack([A, np.ones((len(A), 1))])
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        w -= lr * (A.T @ (p - t) / len(t) + l2 * w)
    return lambda B: ((B - mu) / sd @ w[:-1] + w[-1]) > 0


def boot_ci(vals, n=4000, seed=0):
    rng = np.random.RandomState(seed)
    v = np.array(vals, dtype=float)
    m = [rng.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


names = ["immediate_win", "opponent_threat", "center_control", "late_game_5plus"]
seeds = [0, 1, 2, 3, 4, 5]
res = {"design": "6 seeds, hidden-layer probes vs raw-input control, 70/30 split of all reachable tic-tac-toe states",
       "n_states": len(states), "per_seed": []}
for s in seeds:
    tr, te, Htr, Hte = train_net(s)
    row = {"seed": s}
    net_out = None
    for k, nm in enumerate(names):
        t_tr = C[tr, k].astype(float)
        if t_tr.std() == 0:
            row[nm] = None
            continue
        f = logreg_probe(Htr, t_tr)
        acc = float((f(Hte).astype(int) == C[te, k]).mean())
        # input-space control, same target
        f2 = logreg_probe(X[tr], t_tr)
        acc_in = float((f2(X[te]).astype(int) == C[te, k]).mean())
        # majority baseline on the held-out split
        base = float(max(C[te, k].mean(), 1 - C[te, k].mean()))
        row[nm] = {"hidden": acc, "input": acc_in, "majority": base}
    # outcome accuracy of the trained net itself
    net_out = None
    res["per_seed"].append(row)
    print(f"seed {s}: " + " | ".join(
        f"{nm} {row[nm]['hidden']:.3f} vs in {row[nm]['input']:.3f} (base {row[nm]['majority']:.3f})"
        if row[nm] else f"{nm} n/a" for nm in names), flush=True)

for nm in names:
    h = [r[nm]["hidden"] for r in res["per_seed"] if r[nm]]
    i = [r[nm]["input"] for r in res["per_seed"] if r[nm]]
    b = [r[nm]["majority"] for r in res["per_seed"] if r[nm]]
    res[nm] = {"hidden_mean": float(np.mean(h)), "hidden_ci95": boot_ci(h),
               "input_mean": float(np.mean(i)), "input_ci95": boot_ci(i),
               "majority_mean": float(np.mean(b)),
               "hidden_minus_input": float(np.mean(h) - np.mean(i)),
               "hidden_beats_input_seeds": int(sum(1 for x, z in zip(h, i) if x > z)), "n_seeds": len(h)}
    print(f"{nm}: hidden {res[nm]['hidden_mean']:.3f} CI {res[nm]['hidden_ci95']} | input {res[nm]['input_mean']:.3f} | "
          f"majority {res[nm]['majority_mean']:.3f} | hidden>input in {res[nm]['hidden_beats_input_seeds']}/{res[nm]['n_seeds']} seeds")

json.dump(res, open('ttt_ci_results.json', 'w'), indent=1)
print("wrote ttt_ci_results.json")
