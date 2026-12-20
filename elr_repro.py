"""Row 17: Dropout with Expectation-Linear Regularization (Ma, Gao, Zhou, Wu; rejected ICLR 2017).

Paper claim: standard dropout trains the network on randomly masked sub-nets
but tests it on the full network, so the two disagree; adding a penalty that
pulls the dropout-averaged output toward the deterministic (expectation) output
fixes that mismatch and improves on plain dropout.

CPU/numpy replication at small scale: MNIST MLP 784-256-10, 8k train / 1k test,
20 epochs, 3 seeds, dropout keep-prob 0.5 on the hidden layer, 3 Monte-Carlo
masks per batch. Non-inverted dropout (train masks, scale at test).

Arms:
  plain    - plain dropout, lambda = 0
  elr0.1   - dropout + lambda * mean_batch || mean_k z_k - z_det ||^2
  elr1.0   - same with lambda = 1.0

The regularizer is applied to the pre-softmax outputs, which is the paper's
formulation; the deterministic path uses the expectation mask E[m] = keep.
"""
import numpy as np, gzip, json, time


def imgs(f):
    with gzip.open(f) as g:
        return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255.0


def labs(f):
    with gzip.open(f) as g:
        return np.frombuffer(g.read(), np.uint8, offset=8)


Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:8000], labs('train-labels-idx1-ubyte.gz')[:8000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:1000], labs('t10k-labels-idx1-ubyte.gz')[:1000]
KEEP = 0.5


def init(seed, hidden=256):
    r = np.random.RandomState(seed)
    return [(r.randn(784, hidden) * np.sqrt(2 / 784)).astype(np.float32), np.zeros(hidden, np.float32),
            (r.randn(hidden, 10) * np.sqrt(2 / hidden)).astype(np.float32), np.zeros(10, np.float32)]


def fwd_mask(P, X, mask):
    h = np.maximum(X @ (P[0] * mask) + P[1], 0)
    return h, h @ P[2] + P[3]


def acc(P):
    h = np.maximum(Xte @ (P[0] * KEEP) + P[1], 0)
    return float(((h @ P[2] + P[3]).argmax(1) == yte).mean())


def softmax_ce_grad(z, y):
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    p[np.arange(len(y)), y] -= 1
    return loss, p / len(y)


def train(seed, lam, epochs=20, bs=128, lr=0.2, momentum=0.9, K=3):
    P = init(seed)
    r = np.random.RandomState(seed + 7)
    vel = [np.zeros_like(p) for p in P]
    n = len(Xtr)
    hist = []
    for ep in range(epochs):
        order = r.permutation(n)
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            X, y = Xtr[idx], ytr[idx]
            B = len(y)
            masks = [(r.rand(*P[0].shape) < KEEP).astype(np.float32) for _ in range(K)]
            hs, zs = [], []
            for m in masks:
                h, z = fwd_mask(P, X, m)
                hs.append(h); zs.append(z)
            z_bar = sum(zs) / K
            loss, dz_bar = softmax_ce_grad(z_bar, y)
            h_d, z_d = fwd_mask(P, X, np.full_like(masks[0], KEEP, dtype=np.float32))
            diff = z_bar - z_d
            pen = (diff ** 2).sum(1).mean()
            dz_bar = dz_bar + (2.0 * lam / B) * diff
            dz_d = -(2.0 * lam / B) * diff
            gW1 = np.zeros_like(P[0]); gb1 = np.zeros_like(P[1])
            gW2 = np.zeros_like(P[2]); gb2 = np.zeros_like(P[3])
            for m, h, z in zip(masks, hs, zs):
                dz = dz_bar / K
                gW2 += h.T @ dz
                gb2 += dz.sum(0)
                gh = (dz @ P[2].T) * (h > 0)
                gW1 += (X.T @ gh) * m
                gb1 += gh.sum(0)
            gW2 += h_d.T @ dz_d
            gb2 += dz_d.sum(0)
            gh = (dz_d @ P[2].T) * (h_d > 0)
            gW1 += (X.T @ gh) * KEEP
            gb1 += gh.sum(0)
            for k, g in enumerate([gW1, gb1, gW2, gb2]):
                vel[k] = momentum * vel[k] - lr * g
                P[k] += vel[k]
        hist.append(round(acc(P), 4))
    return acc(P), hist, pen


if __name__ == '__main__':
    out = {'paper': 'Dropout with Expectation-Linear Regularization',
           'note': 'MNIST MLP 784-256-10, 8k/1k, 20 epochs, keep=0.5, K=3 MC masks, non-inverted dropout'}
    res = {}
    t0 = time.time()
    for name, lam in (('plain', 0.0), ('elr0.1', 0.1), ('elr1.0', 1.0)):
        accs, hists = [], []
        for s in (0, 1, 2):
            a, h, _ = train(s, lam)
            accs.append(a); hists.append(h)
            print(name, s, round(a, 4), flush=True)
        res[name] = {'accs': accs, 'mean': float(np.mean(accs)), 'std': float(np.std(accs))}
    res['delta_elr0.1_minus_plain'] = res['elr0.1']['mean'] - res['plain']['mean']
    res['delta_elr1.0_minus_plain'] = res['elr1.0']['mean'] - res['plain']['mean']
    res['seconds'] = round(time.time() - t0, 1)
    out['results'] = res
    json.dump(out, open('elr_results.json', 'w'), indent=2)
    print(json.dumps(res, indent=2))
