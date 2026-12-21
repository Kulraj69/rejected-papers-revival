"""Row 18: An Empirical Analysis of Deep Network Loss Surfaces
(Im, Tao, Branson; rejected ICLR 2017).

Paper claim: minima found by SGD are not isolated points but sit in flat,
connected regions, and the sharpness of a minimum tracks the generalization
gap. They visualise filter-normalised loss surfaces and report that sharper
minima generalise worse.

CPU/numpy replication at small scale: MNIST MLP 784-256-10, 8k train / 1k
test, 15 epochs, 3 seeds, two batch sizes (32 = small batch, 512 = large
batch). For each trained model we estimate the top Hessian eigenvalue of the
training cross-entropy by power iteration with finite-difference
Hessian-vector products, then correlate sharpness with the test error.

The known large-batch/small-batch contrast is the test: if sharpness tracks
generalisation at this scale, the large-batch models should be sharper AND
have a worse test error, with the ordering holding across seeds.
"""
import numpy as np, gzip, json, time


def imgs(f):
    with gzip.open(f) as g:
        return (np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255.0)


def labs(f):
    with gzip.open(f) as g:
        return np.frombuffer(g.read(), np.uint8, offset=8)


Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:8000], labs('train-labels-idx1-ubyte.gz')[:8000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:1000], labs('t10k-labels-idx1-ubyte.gz')[:1000]
H = 256


def unpack(theta):
    i = 0
    W1 = theta[i:i + 784 * H].reshape(784, H); i += 784 * H
    b1 = theta[i:i + H]; i += H
    W2 = theta[i:i + H * 10].reshape(H, 10); i += H * 10
    b2 = theta[i:i + 10]
    return W1, b1, W2, b2


def loss_grad(theta, X, y, need_grad=True):
    W1, b1, W2, b2 = unpack(theta)
    h = np.maximum(X @ W1 + b1, 0)
    z = h @ W2 + b2
    z = z - z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    n = len(y)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    if not need_grad:
        return loss, None
    d = p.copy(); d[np.arange(n), y] -= 1; d /= n
    gW2 = h.T @ d; gb2 = d.sum(0)
    dh = (d @ W2.T) * (h > 0)
    gW1 = X.T @ dh; gb1 = dh.sum(0)
    return loss, np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])


def train(seed, bs, epochs=15, lr=0.1, mom=0.9):
    r = np.random.RandomState(seed)
    theta = np.concatenate([(r.randn(784, H) * np.sqrt(2 / 784)).ravel(), np.zeros(H),
                            (r.randn(H, 10) * np.sqrt(2 / H)).ravel(), np.zeros(10)]).astype(np.float64)
    v = np.zeros_like(theta)
    n = len(Xtr)
    for ep in range(epochs):
        order = r.permutation(n)
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            _, g = loss_grad(theta, Xtr[idx], ytr[idx])
            v = mom * v - lr * g
            theta = theta + v
    return theta


def acc(theta, X, y):
    W1, b1, W2, b2 = unpack(theta)
    h = np.maximum(X @ W1 + b1, 0)
    return float(((h @ W2 + b2).argmax(1) == y).mean())


def top_eig(theta, X, y, iters=8, eps=1e-4):
    """Power iteration on the Hessian via finite-difference Hv products."""
    r = np.random.RandomState(0)
    v = r.randn(theta.size); v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        _, g1 = loss_grad(theta + eps * v, X, y)
        _, g0 = loss_grad(theta, X, y)
        Hv = (g1 - g0) / eps
        lam = float(v @ Hv)
        nv = np.linalg.norm(Hv)
        if nv < 1e-12:
            break
        v = Hv / nv
    return lam


if __name__ == '__main__':
    out = {'paper': 'An Empirical Analysis of Deep Network Loss Surfaces',
           'note': 'MNIST MLP 784-256-10, 8k/1k, 15 epochs, 3 seeds; sharpness = top Hessian eigenvalue of train CE via power iteration'}
    res = {}
    t0 = time.time()
    for name, bs in (('small_batch_32', 32), ('large_batch_512', 512)):
        rows = []
        for s in (0, 1, 2):
            th = train(s, bs)
            tr = acc(th, Xtr, ytr); te = acc(th, Xte, yte)
            lam = top_eig(th, Xtr, ytr)
            rows.append({'seed': s, 'train_acc': tr, 'test_acc': te, 'gap': tr - te, 'top_eig': lam})
            print(name, s, rows[-1], flush=True)
        res[name] = rows
    for name in ('small_batch_32','large_batch_512'):
        res[name + '_mean'] = {k: float(np.mean([r[k] for r in res[name]])) for k in ('train_acc', 'test_acc', 'gap', 'top_eig')}
    allr = res['small_batch_32'] + res['large_batch_512']
    lam = np.array([r['top_eig'] for r in allr]); gap = np.array([r['gap'] for r in allr])
    res['corr_sharpness_gap'] = float(np.corrcoef(lam, gap)[0, 1])
    res['seconds'] = round(time.time() - t0, 1)
    out['results'] = res
    json.dump(out, open('lossurf_results.json', 'w'), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k.endswith('_mean') or k in ('corr_sharpness_gap', 'seconds')}, indent=2))
