"""Row 19: chaos and long-range memory in recurrent networks
(after "A Recurrent Neural Network without Chaos", Laurent & von Brecht,
rejected ICLR 2017).

The paper's thesis is that a vanilla recurrent net trained on long-range
tasks sits in a chaotic regime, and that a network whose dynamics are not
chaotic learns those tasks better. I do not have the paper's own
architecture, so this row tests the thesis rather than the specific model:
the recurrent matrix's spectral radius is swept, the largest Lyapunov
exponent is measured directly for each setting, and the same networks are
trained on a copying task that needs memory over a fixed delay.

Setup: h_t = tanh(W_h h_{t-1} + W_x x_t + b), y_t = W_y h_t, hidden 64,
W_h orthogonal scaled to spectral radius rho. Copying task: 10 random
symbols from an alphabet of 8, then a delay of 20 blanks, then a go symbol,
then the 10 symbols must be reproduced in order. Exact-match accuracy on
held-out sequences. 2 seeds per rho, 1500 Adam steps.

Prediction if the thesis holds: Lyapunov exponent rises with rho, and
accuracy is best at the rho where the exponent is near zero.
"""
import numpy as np, json, time

SYM, BLANK, GO = 8, 0, 9
VOCAB = 10
L, DELAY = 10, 20  # set per difficulty in __main__
H = 64


def make_batch(r, n):
    X = np.zeros((n, L + DELAY + 1 + L, VOCAB), np.float32)
    Y = np.full((n, L + DELAY + 1 + L), -1, np.int64)
    for i in range(n):
        seq = r.randint(1, SYM + 1, size=L)
        t = 0
        for s in seq:
            X[i, t, s] = 1; t += 1
        for _ in range(DELAY):
            X[i, t, BLANK] = 1; t += 1
        X[i, t, GO] = 1; t += 1
        for s in seq:
            X[i, t, BLANK] = 1
            Y[i, t] = s; t += 1
    return X, Y


def init_params(r, rho, seed):
    rs = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rs.randn(H, H))
    Wh = Q * rho
    return {'Wh': Wh.astype(np.float64),
            'Wx': (rs.randn(VOCAB, H) * 0.1).astype(np.float64),
            'b': np.zeros(H), 'Wy': (rs.randn(H, SYM + 1) * 0.1).astype(np.float64),
            'by': np.zeros(SYM + 1)}


def forward(p, X):
    n, T, _ = X.shape
    hs = np.zeros((n, T + 1, H)); hs[:, 0] = 0
    for t in range(T):
        hs[:, t + 1] = np.tanh(X[:, t] @ p['Wx'] + hs[:, t] @ p['Wh'] + p['b'])
    z = hs[:, 1:] @ p['Wy'] + p['by']
    return hs, z


def train(rho, seed, steps=1500, bs=32, lr=0.01):
    r = np.random.RandomState(seed + 99)
    p = init_params(r, rho, seed)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    for step in range(1, steps + 1):
        X, Y = make_batch(r, bs)
        hs, z = forward(p, X)
        z = z - z.max(2, keepdims=True)
        e = np.exp(z); prob = e / e.sum(2, keepdims=True)
        mask = Y >= 0
        dz = prob.copy()
        dz[np.arange(bs)[:, None], np.arange(Y.shape[1])[None, :], np.where(mask, Y, 0)] -= mask
        dz *= mask[:, :, None]; dz /= bs
        gWy = hs[:, 1:].reshape(-1, H).T @ dz.reshape(-1, SYM + 1)
        gby = dz.sum((0, 1))
        dh = (dz @ p['Wy'].T)
        gWh = np.zeros_like(p['Wh']); gWx = np.zeros_like(p['Wx']); gb = np.zeros_like(p['b'])
        for t in range(X.shape[1] - 1, -1, -1):
            da = dh[:, t] * (1 - hs[:, t + 1] ** 2)
            gWh += hs[:, t].T @ da
            gWx += X[:, t].T @ da
            gb += da.sum(0)
            dh[:, t - 1 if t > 0 else 0] += da @ p['Wh'].T if t > 0 else 0
        grads = {'Wh': gWh, 'Wx': gWx, 'b': gb, 'Wy': gWy, 'by': gby}
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v2[k] = 0.999 * v2[k] + 0.001 * grads[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8)
    return p


def exact_match(p, seed=1234, n=200):
    r = np.random.RandomState(seed)
    X, Y = make_batch(r, n)
    _, z = forward(p, X)
    pred = z.argmax(2)
    ok = ((pred == Y) | (Y < 0)).all(1)
    tok = ((pred == Y) & (Y >= 0)).sum() / float((Y >= 0).sum())
    return float(ok.mean()), float(tok)


def lyapunov(p, steps=200, eps=1e-6, seed=7):
    r = np.random.RandomState(seed)
    h = r.randn(H) * 0.5
    d = r.randn(H); d /= np.linalg.norm(d)
    x = np.zeros(VOCAB); x[BLANK] = 1
    tot = 0.0
    for _ in range(steps):
        h2 = h + eps * d
        h = np.tanh(x @ p['Wx'] + p['Wh'] @ h + p['b'])
        h2 = np.tanh(x @ p['Wx'] + p['Wh'] @ h2 + p['b'])
        d = (h2 - h) / eps
        nrm = np.linalg.norm(d)
        if nrm < 1e-14:
            return -99.0
        tot += np.log(nrm)
        d /= nrm
    return float(tot / steps)


if __name__ == '__main__':
    out = {'paper': 'A Recurrent Neural Network without Chaos (thesis test)',
           'note': 'copying task, hidden 64, 2 seeds per spectral radius, 1500 Adam steps, two difficulty settings'}
    res = {}
    t0 = time.time()
    for tag, (L_, D_) in (('hard_L10_D20', (10, 20)), ('easy_L5_D10', (5, 10))):
        globals()['L'], globals()['DELAY'] = L_, D_
        res[tag] = {}
        for rho in (0.5, 1.0, 1.5, 2.5):
            p0 = init_params(None, rho, 0)
            lam = lyapunov(p0)
            em, tk = [], []
            for s in (0, 1):
                p = train(rho, s)
                a, b = exact_match(p)
                em.append(a); tk.append(b)
                print(tag, 'rho', rho, 'seed', s, 'exact', round(a, 3), 'token', round(b, 3), flush=True)
            res[tag][str(rho)] = {'lyapunov_init': lam, 'exact': em, 'token': tk,
                                  'mean_exact': float(np.mean(em)), 'mean_token': float(np.mean(tk))}
    res['seconds'] = round(time.time() - t0, 1)
    out['results'] = res
    json.dump(out, open('rnnchaos_results.json', 'w'), indent=2)
    print(json.dumps(res, indent=2))
