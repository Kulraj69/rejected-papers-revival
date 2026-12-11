"""Row 1c: confident-penalty, paired seed comparison with bootstrap CIs.

Question: is the reported accuracy gain from beta=0.5 outside seed noise?
Design: same data, same init per seed, beta=0.0 vs beta=0.5 paired across seeds.
Report: mean paired difference, bootstrap 95% CI over seeds, and per-seed values.
Honest limit: n=6 seeds, one hidden size, one dataset slice.
"""
import numpy as np, gzip, json, time

def imgs(f):
    with gzip.open(f) as g:
        return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1, 784) / 255.0

def labs(f):
    with gzip.open(f) as g:
        return np.frombuffer(g.read(), np.uint8, offset=8)

Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:8000], labs('train-labels-idx1-ubyte.gz')[:8000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:1000], labs('t10k-labels-idx1-ubyte.gz')[:1000]


def run(seed, beta, epochs=12, bs=64, lr=0.1, hidden=256):
    rng = np.random.RandomState(seed)
    W1 = rng.randn(784, hidden) * np.sqrt(2 / 784); b1 = np.zeros(hidden)
    W2 = rng.randn(hidden, 10) * np.sqrt(2 / hidden); b2 = np.zeros(10)
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            xb, yb = Xtr[idx[i:i + bs]], ytr[idx[i:i + bs]]
            h = np.maximum(0, xb @ W1 + b1)
            s = h @ W2 + b2; s -= s.max(1, keepdims=True)
            e = np.exp(s); p = e / e.sum(1, keepdims=True)
            oh = np.zeros_like(p); oh[np.arange(len(yb)), yb] = 1
            H = -(p * np.log(p + 1e-12)).sum(1, keepdims=True)
            ds = (p - oh) / len(yb) + beta * (p * (np.log(p + 1e-12) + H)) / len(yb)
            gW2, gb2 = h.T @ ds, ds.sum(0)
            dh = ds @ W2.T; dh[h <= 0] = 0
            gW1, gb1 = xb.T @ dh, dh.sum(0)
            W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    h = np.maximum(0, Xte @ W1 + b1)
    s = h @ W2 + b2; s -= s.max(1, keepdims=True)
    e = np.exp(s); p = e / e.sum(1, keepdims=True)
    pred = p.argmax(1)
    acc = float((pred == yte).mean())
    err = pred != yte
    err_conf = float(p.max(1)[err].mean()) if err.any() else 0.0
    ece_bins = 10
    conf = p.max(1); correct = (~err).astype(float)
    ece = 0.0
    for b in range(ece_bins):
        lo, hi = b / ece_bins, (b + 1) / ece_bins
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {"acc": acc, "err_conf": err_conf, "ece": float(ece)}


def boot_ci(diffs, n=10000, seed=0):
    rng = np.random.RandomState(seed)
    d = np.array(diffs)
    means = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


t0 = time.time()
seeds = [0, 1, 2, 3, 4, 5]
out = {"design": "paired across seeds, beta=0.0 vs beta=0.5, MNIST 8k train / 1k test, hidden 256, 12 epochs",
       "seeds": seeds, "per_seed": []}
for s in seeds:
    a = run(s, 0.0)
    b = run(s, 0.5)
    out["per_seed"].append({"seed": s, "beta0": a, "beta05": b})
    print(f"seed {s}: acc {a['acc']:.4f} -> {b['acc']:.4f} | err_conf {a['err_conf']:.3f} -> {b['err_conf']:.3f} | ece {a['ece']:.3f} -> {b['ece']:.3f}", flush=True)

for metric in ["acc", "err_conf", "ece"]:
    d = [r["beta05"][metric] - r["beta0"][metric] for r in out["per_seed"]]
    lo, hi = boot_ci(d)
    out[metric] = {"mean_diff": float(np.mean(d)), "ci95": [lo, hi], "diffs": d,
                   "beta0_mean": float(np.mean([r["beta0"][metric] for r in out["per_seed"]])),
                   "beta05_mean": float(np.mean([r["beta05"][metric] for r in out["per_seed"]])),
                   "sign_consistent": bool(all(x > 0 for x in d) or all(x < 0 for x in d))}
    print(f"{metric}: beta0 {out[metric]['beta0_mean']:.4f} vs beta0.5 {out[metric]['beta05_mean']:.4f} "
          f"diff {out[metric]['mean_diff']:+.4f} CI95 [{lo:+.4f},{hi:+.4f}] all-same-sign={out[metric]['sign_consistent']}", flush=True)

out["runtime_seconds"] = round(time.time() - t0, 1)
json.dump(out, open('confpen_ci_results.json', 'w'), indent=1)
print("wrote confpen_ci_results.json", out["runtime_seconds"], "s")
