"""Row 14: Nonparametric Neural Networks (rejected ICLR 2017).

Paper claim: instead of an expensive global search over network sizes, grow
the network during a single training cycle, adding units and letting an L2
penalty eliminate redundant ones, and still reach good accuracy.

CPU/numpy replication at small scale. MNIST MLP, 8k train / 1k test.
Protocol:
  - grown: start with 8 hidden units. Every 3 epochs, if validation accuracy
    has improved by less than 0.2 points over the last checkpoint, append 8
    new units (small random init) and continue. L2 penalty on hidden weights
    throughout. 24 epochs total.
  - fixed-8, fixed-32, fixed-128, fixed-256: same 24 epochs, same lr, no growth.
Honest deviations from the paper, stated rather than papered over:
  - the paper's AdaRad optimizer is not implemented; plain SGD with momentum
    is used for every arm, so the comparison isolates growth, not the optimizer.
  - "eliminating redundant units" is approximated by the L2 penalty only; no
    unit is explicitly deleted.
The claim tested is narrow: does growth reach the accuracy of the best fixed
size in one training cycle, without a size search?
"""
import numpy as np, gzip, json, time


def imgs(f):
    with gzip.open(f) as g:
        return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1, 784) / 255.0


def labs(f):
    with gzip.open(f) as g:
        return np.frombuffer(g.read(), np.uint8, offset=8)


Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:8000], labs('train-labels-idx1-ubyte.gz')[:8000]
Xva, yva = Xtr[7000:], ytr[7000:]      # last 1k of train as the growth signal
Xtr, ytr = Xtr[:7000], ytr[:7000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:1000], labs('t10k-labels-idx1-ubyte.gz')[:1000]


def forward(X, W1, b1, W2, b2):
    h = np.maximum(0, X @ W1 + b1)
    return h, h @ W2 + b2


def accuracy(X, y, W1, b1, W2, b2):
    _, z = forward(X, W1, b1, W2, b2)
    return float((np.argmax(z, axis=1) == y).mean())


def epoch(rng, W1, b1, W2, b2, lr, l2, bs=64, mom=0.9, state=None):
    if state is None:
        state = {'W1': np.zeros_like(W1), 'W2': np.zeros_like(W2), 'b1': np.zeros_like(b1), 'b2': np.zeros_like(b2)}
    idx = rng.permutation(len(Xtr))
    for i in range(0, len(Xtr) - bs + 1, bs):
        xb, yb = Xtr[idx[i:i + bs]], ytr[idx[i:i + bs]]
        h, z = forward(xb, W1, b1, W2, b2)
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        d = p.copy()
        d[np.arange(len(yb)), yb] -= 1.0
        d /= len(yb)
        gW2 = h.T @ d + l2 * W2
        gb2 = d.sum(axis=0)
        dh = (d @ W2.T) * (h > 0)
        gW1 = xb.T @ dh + l2 * W1
        gb1 = dh.sum(axis=0)
        for k, g in (('W1', gW1), ('W2', gW2), ('b1', gb1), ('b2', gb2)):
            state[k] = mom * state[k] - lr * g
        W1 += state['W1']; W2 += state['W2']; b1 += state['b1']; b2 += state['b2']
    return W1, b1, W2, b2, state


def grow(W1, b1, W2, b2, n_new, rng):
    H = W1.shape[1]
    w1new = rng.randn(W1.shape[0], n_new) * np.sqrt(2 / W1.shape[0])
    w2new = rng.randn(n_new, W2.shape[1]) * np.sqrt(2 / (H + n_new))
    W1 = np.concatenate([W1, w1new], axis=1)
    b1 = np.concatenate([b1, np.zeros(n_new)])
    W2 = np.concatenate([W2, w2new], axis=0)
    return W1, b1, W2, b2


def run(seed, hidden0, grow_every=3, min_gain=0.002, epochs=24, lr=0.08, l2=1e-4, max_hidden=256, do_grow=False):
    rng = np.random.RandomState(seed)
    W1 = rng.randn(784, hidden0) * np.sqrt(2 / 784)
    b1 = np.zeros(hidden0)
    W2 = rng.randn(hidden0, 10) * np.sqrt(2 / hidden0)
    b2 = np.zeros(10)
    state = None
    curve, sizes = [], []
    best = -1.0
    for ep in range(epochs):
        W1, b1, W2, b2, state = epoch(rng, W1, b1, W2, b2, lr, l2, state=state)
        va = accuracy(Xva, yva, W1, b1, W2, b2)
        curve.append(accuracy(Xte, yte, W1, b1, W2, b2))
        sizes.append(int(W1.shape[1]))
        if do_grow and (ep + 1) % grow_every == 0 and W1.shape[1] < max_hidden:
            if va - best < min_gain:
                W1, b1, W2, b2 = grow(W1, b1, W2, b2, 8, rng)
                state = None      # momentum buffers no longer match the shape
            best = max(best, va)
    return {'seed': seed, 'final_acc': curve[-1], 'curve': curve, 'sizes': sizes,
            'params': int(W1.size + W2.size)}


if __name__ == '__main__':
    t0 = time.time()
    out = {'grown': [], 'fixed8': [], 'fixed32': [], 'fixed128': [], 'fixed256': []}
    for seed in (0, 1, 2):
        out['grown'].append(run(seed, 8, do_grow=True))
        out['fixed8'].append(run(seed, 8))
        out['fixed32'].append(run(seed, 32))
        out['fixed128'].append(run(seed, 128))
        out['fixed256'].append(run(seed, 256))
    summ = {}
    for k, v in out.items():
        accs = [r['final_acc'] for r in v]
        summ[k] = {'mean': float(np.mean(accs)), 'per_seed': accs,
                   'final_hidden': [r['sizes'][-1] for r in v],
                   'params': [r['params'] for r in v]}
    best_fixed = max(summ[k]['mean'] for k in ('fixed8', 'fixed32', 'fixed128', 'fixed256'))
    summ['grown_vs_best_fixed'] = float(summ['grown']['mean'] - best_fixed)
    summ['grown_vs_fixed256'] = float(summ['grown']['mean'] - summ['fixed256']['mean'])
    summ['runtime_sec'] = round(time.time() - t0, 1)
    json.dump({'summary': summ, 'runs': out}, open('npnn_results.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))
