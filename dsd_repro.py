"""Row 13: DSD - Dense-Sparse-Dense training (Han et al., rejected ICLR 2017).

Paper claim: train dense, prune the small weights and retrain under the
sparsity constraint, then remove the constraint (pruned weights reset to
zero) and retrain again. DSD improves accuracy over plain dense training
(ImageNet: GoogLeNet +1.1%, VGG-16 +4.3%, ResNet-18/50 +1.2/+1.1%).

CPU/numpy replication: MNIST MLP 784-256-10, 8k train / 1k test, 3 seeds.
Equal-budget control: the baseline trains dense for 14 epochs; DSD spends
6 dense + 4 sparse + 4 re-dense = 14 epochs, same data order rule, same lr.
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


def accuracy(W1, b1, W2, b2):
    h = np.maximum(0, Xte @ W1 + b1)
    return float((np.argmax(h @ W2 + b2, axis=1) == yte).mean())


def step(xb, yb, W1, b1, W2, b2, lr, masks=None):
    h = np.maximum(0, xb @ W1 + b1)
    z = h @ W2 + b2
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    d = p.copy()
    d[np.arange(len(yb)), yb] -= 1.0
    d /= len(yb)
    gW2 = h.T @ d
    gb2 = d.sum(axis=0)
    dh = (d @ W2.T) * (h > 0)
    gW1 = xb.T @ dh
    gb1 = dh.sum(axis=0)
    if masks is not None:
        m1, m2 = masks
        gW1 = gW1 * m1
        gW2 = gW2 * m2
    W1 = W1 - lr * gW1
    W2 = W2 - lr * gW2
    b1 = b1 - lr * gb1
    b2 = b2 - lr * gb2
    if masks is not None:
        W1 = W1 * m1
        W2 = W2 * m2
    return W1, b1, W2, b2


def epochs_run(n, seed, W1, b1, W2, b2, lr, masks=None):
    rng = np.random.RandomState(seed + 1000 * n)
    bs = 64
    for i in range(0, len(Xtr) - bs + 1, bs):
        idx = rng.permutation(len(Xtr))[i:i + bs]
        W1, b1, W2, b2 = step(Xtr[idx], ytr[idx], W1, b1, W2, b2, lr, masks)
    return W1, b1, W2, b2


def init(seed, hidden=256):
    rng = np.random.RandomState(seed)
    return (rng.randn(784, hidden) * np.sqrt(2 / 784), np.zeros(hidden),
            rng.randn(hidden, 10) * np.sqrt(2 / hidden), np.zeros(10))


def dense_baseline(seed, total_epochs=14, lr=0.1):
    W1, b1, W2, b2 = init(seed)
    curve = []
    for e in range(total_epochs):
        W1, b1, W2, b2 = epochs_run(e, seed, W1, b1, W2, b2, lr)
        curve.append(accuracy(W1, b1, W2, b2))
    return curve


def dsd(seed, prune_frac=0.5, lr=0.1):
    W1, b1, W2, b2 = init(seed)
    curve = []
    e = 0
    for _ in range(6):                      # dense
        W1, b1, W2, b2 = epochs_run(e, seed, W1, b1, W2, b2, lr)
        curve.append(accuracy(W1, b1, W2, b2)); e += 1
    # prune: keep the largest |w| in each weight matrix
    def mask_for(W):
        thr = np.quantile(np.abs(W), prune_frac)
        return (np.abs(W) > thr).astype(np.float64)
    m1, m2 = mask_for(W1), mask_for(W2)
    W1, W2 = W1 * m1, W2 * m2
    kept1, kept2 = float(m1.mean()), float(m2.mean())
    for _ in range(4):                      # sparse retrain
        W1, b1, W2, b2 = epochs_run(e, seed, W1, b1, W2, b2, lr, (m1, m2))
        curve.append(accuracy(W1, b1, W2, b2)); e += 1
    # re-dense: drop the constraint; pruned weights stay at zero and re-learn
    for _ in range(4):
        W1, b1, W2, b2 = epochs_run(e, seed, W1, b1, W2, b2, lr)
        curve.append(accuracy(W1, b1, W2, b2)); e += 1
    return curve, {'kept_frac_W1': kept1, 'kept_frac_W2': kept2}


if __name__ == '__main__':
    t0 = time.time()
    out = {'dense': [], 'dsd': []}
    for seed in (0, 1, 2):
        out['dense'].append(dense_baseline(seed))
        c, info = dsd(seed)
        out['dsd'].append({'curve': c, **info})
    d = np.array([c[-1] for c in out['dense']])
    s = np.array([r['curve'][-1] for r in out['dsd']])
    # best-in-flow values, in case the flows peak before the last epoch
    summary = {
        'dense_final': d.tolist(), 'dense_mean': float(d.mean()),
        'dsd_final': s.tolist(), 'dsd_mean': float(s.mean()),
        'delta': float(s.mean() - d.mean()), 'delta_per_seed': (s - d).tolist(),
        'dense_best_mean': float(np.mean([max(c) for c in out['dense']])),
        'dsd_best_mean': float(np.mean([max(r['curve']) for r in out['dsd']])),
        'kept_frac': [r['kept_frac_W1'] for r in out['dsd']],
        'runtime_sec': round(time.time() - t0, 1),
    }
    json.dump({'summary': summary, 'curves': out}, open('dsd_results.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))
