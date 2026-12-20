"""Row 16: Incremental Network Quantization (Zhou, Yao, Guo, Xu, Chen; rejected ICLR 2017).

Paper claim: weights can be quantized to powers of two with near-lossless
accuracy if quantization is done *incrementally* - one group of weights at a
time, largest magnitude first, with the still-full-precision weights retrained
after each stage to compensate.

CPU/numpy replication at small scale: MNIST MLP 784-256-10, 8k train / 1k
test, 3 seeds. Quantization grid: sign * 2^p, p = clip(round(log2|w|), -8, s)
with s = floor(log2 max|w|) per layer, i.e. every weight is a power of two in
[2^-8, 2^s] (about 4.2 bits of information per weight including the sign).

Three arms, all with the same total epoch budget (22 epochs):
  full      - full precision, 22 epochs
  oneshot   - train 10 epochs full precision, quantize ALL weights at once,
              then fine-tune 12 epochs with a straight-through estimator
  inq       - train 10 epochs full precision, then 3 stages (50%, 75%, 100%
              of weights quantized, largest magnitude first), 4 epochs each,
              retraining only the not-yet-quantized weights

Honest reporting: the paper's ImageNet/ResNet-18 numbers are not reachable
here. What this tests is the mechanism claim - that incremental partial
retraining beats quantizing everything at once under the same budget.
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


def init(seed, hidden=256):
    r = np.random.RandomState(seed)
    return [r.randn(784, hidden) * np.sqrt(2 / 784), np.zeros(hidden),
            r.randn(hidden, 10) * np.sqrt(2 / hidden), np.zeros(10)]


def quant_pow2(W):
    """Nearest power of two per weight, clipped to the layer's own exponent range."""
    s = np.floor(np.log2(np.max(np.abs(W))))
    mag = np.abs(W)
    with np.errstate(divide='ignore'):
        p = np.round(np.log2(np.where(mag > 0, mag, 1e-12)))
    p = np.clip(p, s - 8, s)
    return np.sign(W) * np.power(2.0, p)


def forward(P, X):
    W1, b1, W2, b2 = P
    h = np.maximum(X @ W1 + b1, 0)
    return h, h @ W2 + b2


def accuracy(P):
    _, z = forward(P, Xte)
    return float((z.argmax(1) == yte).mean())


def train(P, epochs, seed, lr=0.1, bs=64, freeze=None, momentum=0.9, quant_mask=None):
    """freeze: list of bool arrays marking weights that must not move."""
    r = np.random.RandomState(seed + 1000)
    vel = [np.zeros_like(p) for p in P]
    n = len(Xtr)
    for ep in range(epochs):
        order = r.permutation(n)
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            X, y = Xtr[idx], ytr[idx]
            h, z = forward(P, X)
            z = z - z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            p[np.arange(len(y)), y] -= 1
            p /= len(y)
            gW2 = h.T @ p
            gb2 = p.sum(0)
            gh = (p @ P[2].T) * (h > 0)
            gW1 = X.T @ gh
            gb1 = gh.sum(0)
            grads = [gW1, gb1, gW2, gb2]
            for k, g in enumerate(grads):
                vel[k] = momentum * vel[k] - lr * g
                if freeze is not None and freeze[k] is not None:
                    P[k][freeze[k]] += vel[k][freeze[k]]
                else:
                    P[k] += vel[k]
            if quant_mask is not None:
                for k in (0, 2):
                    m = quant_mask[k]
                    if m is not None:
                        P[k] = np.where(m, quant_pow2(P[k]), P[k])
    return P


def run(seed, arm):
    P = init(seed)
    if arm == 'full':
        train(P, 22, seed)
        return accuracy(P)
    # shared first phase
    train(P, 10, seed)
    if arm == 'oneshot':
        qm = [np.ones_like(P[0], bool), None, np.ones_like(P[2], bool), None]
        for k in (0, 2):
            P[k] = quant_pow2(P[k])
        train(P, 12, seed, quant_mask=qm)   # STE: gradient flows, weights re-quantized each step
        return accuracy(P)
    # inq: 3 stages
    for frac, ep in ((0.50, 4), (0.75, 4), (1.00, 4)):
        qm = [np.zeros_like(P[0], bool), None, np.zeros_like(P[2], bool), None]
        for k in (0, 2):
            W = P[k]
            flat = np.abs(W).ravel()
            thr = np.quantile(flat, 1 - frac)
            qm[k] = np.abs(W) >= thr
            P[k] = np.where(qm[k], quant_pow2(W), W)
        freeze = [qm[0], None, qm[2], None]   # only unquantized weights retrain
        train(P, ep, seed, freeze=freeze, quant_mask=qm)
    return accuracy(P)


if __name__ == '__main__':
    out = {'paper': 'Incremental Network Quantization', 'note': 'MNIST MLP 784-256-10, 8k/1k, 22 epochs total'}
    res = {}
    t0 = time.time()
    for arm in ('full', 'oneshot', 'inq'):
        accs = [run(s, arm) for s in (0, 1, 2)]
        res[arm] = {'accs': accs, 'mean': float(np.mean(accs)), 'std': float(np.std(accs))}
        print(arm, res[arm], flush=True)
    res['delta_inq_minus_oneshot'] = res['inq']['mean'] - res['oneshot']['mean']
    res['delta_inq_minus_full'] = res['inq']['mean'] - res['full']['mean']
    res['bits_per_weight'] = 4.2
    res['seconds'] = round(time.time() - t0, 1)
    out['results'] = res
    json.dump(out, open('inq_results.json', 'w'), indent=2)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=2))
