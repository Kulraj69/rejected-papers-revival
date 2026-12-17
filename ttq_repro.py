"""Row 12: Trained Ternary Quantization (Zhu et al., rejected ICLR 2017).

Paper claim: weights reduced to ternary values {-a, 0, +b} with *trained*
scaling factors a, b show very little accuracy degradation and can even
improve accuracy over full precision.

CPU/numpy replication at small scale: MNIST MLP 784-256-10, 8k train / 1k
test, 3 seeds. TTQ applied to both weight matrices, threshold Delta = 0.7 *
mean|W| (paper's setting), a and b learned by gradient (dL/da = sum of
grad_W over the positive mask, dL/db = sum over the negative mask).

Honest reporting: we report both full-precision and ternary test accuracy,
plus the parameter-storage ratio (2-bit weights + one float per layer).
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


def ternarize(W, a, b):
    delta = 0.7 * np.mean(np.abs(W))
    mask_p = (W > delta).astype(np.float64)
    mask_n = (W < -delta).astype(np.float64)
    Wt = a * mask_p - b * mask_n
    return Wt, mask_p, mask_n


def run(seed, ternary, epochs=20, bs=64, lr=0.1, lrs=0.02, hidden=256):
    rng = np.random.RandomState(seed)
    W1 = rng.randn(784, hidden) * np.sqrt(2 / 784)
    b1 = np.zeros(hidden)
    W2 = rng.randn(hidden, 10) * np.sqrt(2 / hidden)
    b2 = np.zeros(10)
    # learned ternary scales (init at the mean |W| of the full-precision init)
    a1 = np.mean(np.abs(W1)) + 0.0
    c1 = np.mean(np.abs(W1)) + 0.0
    a2 = np.mean(np.abs(W2)) + 0.0
    c2 = np.mean(np.abs(W2)) + 0.0

    curve = []
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr) - bs + 1, bs):
            xb = Xtr[idx[i:i + bs]]
            yb = ytr[idx[i:i + bs]]
            if ternary:
                W1f, m1p, m1n = ternarize(W1, a1, c1)
                W2f, m2p, m2n = ternarize(W2, a2, c2)
            else:
                W1f, W2f = W1, W2
            h = np.maximum(0, xb @ W1f + b1)
            z = h @ W2f + b2
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            d = p.copy()
            d[np.arange(len(yb)), yb] -= 1.0
            d /= len(yb)
            gW2 = h.T @ d
            gb2 = d.sum(axis=0)
            dh = (d @ W2f.T) * (h > 0)
            gW1 = xb.T @ dh
            gb1 = dh.sum(axis=0)
            # straight-through to the latent weights
            W1 -= lr * gW1
            W2 -= lr * gW2
            b1 -= lr * gb1
            b2 -= lr * gb2
            if ternary:
                # scale gradients: sum of the straight-through grads over each mask
                # scale gradients: mean over each mask, so their magnitude is
                # comparable to the per-weight gradients (a raw sum diverges)
                a1 -= lrs * np.sum(gW1 * m1p) / max(m1p.sum(), 1)
                c1 += lrs * np.sum(gW1 * m1n) / max(m1n.sum(), 1)
                a2 -= lrs * np.sum(gW2 * m2p) / max(m2p.sum(), 1)
                c2 += lrs * np.sum(gW2 * m2n) / max(m2n.sum(), 1)
                a1, c1 = max(a1, 1e-4), max(c1, 1e-4)
                a2, c2 = max(a2, 1e-4), max(c2, 1e-4)
        if ternary:
            W1c, _, _ = ternarize(W1, a1, c1)
            W2c, _, _ = ternarize(W2, a2, c2)
        else:
            W1c, W2c = W1, W2
        hc = np.maximum(0, Xte @ W1c + b1)
        curve.append(float((np.argmax(hc @ W2c + b2, axis=1) == yte).mean()))

    if ternary:
        W1f, m1p, m1n = ternarize(W1, a1, c1)
        W2f, m2p, m2n = ternarize(W2, a2, c2)
    else:
        W1f, W2f = W1, W2
        m1p = m1n = m2p = m2n = None
    h = np.maximum(0, Xte @ W1f + b1)
    pred = np.argmax(h @ W2f + b2, axis=1)
    acc = float((pred == yte).mean())

    out = {'seed': seed, 'ternary': ternary, 'test_acc': acc, 'curve': curve}
    if ternary:
        nnz = float(m1p.sum() + m1n.sum() + m2p.sum() + m2n.sum())
        total = float(W1.size + W2.size)
        out.update({
            'a1': float(a1), 'b1_scale': float(c1), 'a2': float(a2), 'b2_scale': float(c2),
            'nonzero_frac': nnz / total,
            'storage_bits_ternary': 2 * total + 32 * 4,
            'storage_bits_full': 32 * total,
            'compression': (32 * total) / (2 * total + 32 * 4),
        })
    return out


if __name__ == '__main__':
    t0 = time.time()
    res = {'full': [], 'ternary': []}
    for seed in (0, 1, 2):
        res['full'].append(run(seed, False))
        res['ternary'].append(run(seed, True))
    fa = np.array([r['test_acc'] for r in res['full']])
    ta = np.array([r['test_acc'] for r in res['ternary']])
    summary = {
        'full_mean': float(fa.mean()), 'full_per_seed': fa.tolist(),
        'ternary_mean': float(ta.mean()), 'ternary_per_seed': ta.tolist(),
        'delta': float(ta.mean() - fa.mean()),
        'delta_per_seed': (ta - fa).tolist(),
        'nonzero_frac_mean': float(np.mean([r['nonzero_frac'] for r in res['ternary']])),
        'compression': float(np.mean([r['compression'] for r in res['ternary']])),
        'runtime_sec': round(time.time() - t0, 1),
    }
    json.dump({'summary': summary, 'runs': res}, open('ttq_results.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))
