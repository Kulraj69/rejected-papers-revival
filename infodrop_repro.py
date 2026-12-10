# Information Dropout: Learning Optimal Representations Through Noisy Computation
# (Achille & Soatto, rejected ICLR 2017; arXiv:1611.01353)
#
# Claims tested at CPU scale on MNIST:
#  (a) multiplicative-noise regularization ("information dropout") generalizes comparably or better
#      than binary dropout, especially on smaller models;
#  (b) it makes the representation more insensitive to nuisance factors (occlusion).
#
# Implementation note: we use a simplified IB penalty. For multiplicative Gaussian noise
# z = a * m, m ~ N(1, alpha^2) with alpha = softplus(rho) per hidden unit, the KL term
# KL(p(z|x) || p(z)) is approximated by -log(alpha) per unit (the paper's leading term),
# scaled by beta. Noise is multiplicative and mean-1 at both train and test time; at test
# time we use the mean (no sampling), as the paper does.
import gzip, json
import numpy as np

TRAIN_N = 6000
VAL_N = 1000
TEST_N = 2000
EPOCHS = 4
BATCH = 128
LR = 1e-3
KEEP = 0.5
BETA = 0.01
SEEDS = [0, 1]
WIDTHS = [64, 256]
MODES = ["none", "dropout", "infodrop"]


def load_images(path):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 784).astype(np.float32) / 255.0


def load_labels(path):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8, offset=8)
    return data.astype(np.int64)


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def occlude(X, rng, size=12):
    Xo = X.copy()
    n = X.shape[0]
    rs = rng.integers(0, 28 - size, size=n)
    cs = rng.integers(0, 28 - size, size=n)
    for k in range(n):
        patch = Xo[k].reshape(28, 28)
        patch[rs[k]:rs[k] + size, cs[k]:cs[k] + size] = 1.0
    return Xo


class MLP:
    def __init__(self, d_in, hidden, d_out, seed, mode, beta=BETA):
        rng = np.random.default_rng(seed)
        self.mode = mode
        self.beta = beta
        self.W1 = (rng.standard_normal((d_in, hidden)) * np.sqrt(2.0 / d_in)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden, d_out)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.zeros(d_out, dtype=np.float32)
        self.rho = np.full(hidden, -1.0, dtype=np.float32)  # softplus(-1) ~ 0.31 initial noise std
        self.m = {}
        self.v = {}
        for name in ("W1", "b1", "W2", "b2", "rho"):
            self.m[name] = np.zeros_like(getattr(self, name))
            self.v[name] = np.zeros_like(getattr(self, name))
        self.t = 0

    def forward(self, X, rng=None):
        h = X @ self.W1 + self.b1
        a = np.maximum(h, 0.0)
        if self.mode == "none" or rng is None:
            z = a
            cache_noise = None
        elif self.mode == "dropout":
            mask = (rng.random(a.shape) < KEEP).astype(np.float32) / KEEP
            z = a * mask
            cache_noise = mask
        else:
            alpha = softplus(self.rho)
            eps = rng.standard_normal(a.shape).astype(np.float32)
            m = 1.0 + alpha * eps
            z = a * m
            cache_noise = (eps, alpha)
        out = z @ self.W2 + self.b2
        return out, (X, a, z, cache_noise)

    def step(self, X, y, rng):
        logits, cache = self.forward(X, rng)
        X_in, a, z, cache_noise = cache
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        n = X.shape[0]
        loss = -np.log(p[np.arange(n), y] + 1e-9).mean()
        dlogits = p
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n

        gW2 = z.T @ dlogits
        gb2 = dlogits.sum(axis=0)
        dz = dlogits @ self.W2.T
        if cache_noise is None:
            da = dz
            grho = None
        elif self.mode == "dropout":
            da = dz * cache_noise
            grho = None
        else:
            eps, alpha = cache_noise
            da = dz * (1.0 + alpha * eps)
            # dL/dalpha = sum_batch dz * a * eps ; plus KL term d(-beta*log alpha)/dalpha = -beta/alpha
            dalpha = (dz * a * eps).sum(axis=0) - self.beta / (alpha + 1e-8)
            grho = dalpha * sigmoid(self.rho)
        dh = da * (a > 0)
        gW1 = X_in.T @ dh
        gb1 = dh.sum(axis=0)

        grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
        if grho is not None:
            grads["rho"] = grho
        self.t += 1
        b1p, b2p = 0.9, 0.999
        for name, g in grads.items():
            self.m[name] = b1p * self.m[name] + (1 - b1p) * g
            self.v[name] = b2p * self.v[name] + (1 - b2p) * (g * g)
            mh = self.m[name] / (1 - b1p ** self.t)
            vh = self.v[name] / (1 - b2p ** self.t)
            getattr(self, name)[...] -= LR * mh / (np.sqrt(vh) + 1e-8)
        return loss

    def accuracy(self, X, y):
        logits, _ = self.forward(X, None)
        return float((logits.argmax(axis=1) == y).mean())


def train(mode, width, seed, Xtr, ytr, Xte, yte, Xocc, yocc, beta=BETA):
    rng = np.random.default_rng(1000 + seed)
    net = MLP(784, width, 10, seed, mode, beta)
    for _ in range(EPOCHS):
        order = rng.permutation(len(Xtr))
        for start in range(0, len(Xtr), BATCH):
            idx = order[start:start + BATCH]
            net.step(Xtr[idx], ytr[idx], rng)
    return {
        "clean_acc": net.accuracy(Xte, yte),
        "occluded_acc": net.accuracy(Xocc, yocc),
        "noise_std_final": float(softplus(net.rho).mean()) if mode == "infodrop" else None,
    }


def main():
    Xtr = load_images("/tmp/revival/train-images-idx3-ubyte.gz")
    ytr = load_labels("/tmp/revival/train-labels-idx1-ubyte.gz")
    Xte_all = load_images("/tmp/revival/t10k-images-idx3-ubyte.gz")
    yte_all = load_labels("/tmp/revival/t10k-labels-idx1-ubyte.gz")
    Xtr, ytr = Xtr[:TRAIN_N], ytr[:TRAIN_N]
    Xte, yte = Xte_all[:TEST_N], yte_all[:TEST_N]
    occ_rng = np.random.default_rng(7)
    Xocc = occlude(Xte, occ_rng, size=8)

    out = {
        "paper": "Information Dropout (Achille & Soatto), arXiv:1611.01353, rejected ICLR 2017",
        "setup": f"MNIST {TRAIN_N} train, {TEST_N} test, MLP 784-H-10 ReLU, Adam {LR}, {EPOCHS} epochs, "
                 f"dropout keep {KEEP}, infodrop beta {BETA}",
        "nuisance": "8x8 white square placed at a random position in each test image",
        "results": {},
    }
    grid = [(w, m, BETA) for w in WIDTHS for m in MODES]
    grid += [(w, "infodrop", b) for w in WIDTHS for b in (0.05, 0.2)]
    for width, mode, beta in grid:
        if True:
            runs = [train(mode, width, s, Xtr, ytr, Xte, yte, Xocc, yte, beta) for s in SEEDS]
            clean = [r["clean_acc"] for r in runs]
            occ = [r["occluded_acc"] for r in runs]
            out["results"][f"{mode}_w{width}_beta{beta}"] = {
                "clean_acc": clean, "clean_mean": float(np.mean(clean)),
                "occluded_acc": occ, "occluded_mean": float(np.mean(occ)),
                "drop": float(np.mean(clean) - np.mean(occ)),
                "noise_std_final": [r["noise_std_final"] for r in runs],
            }
            print(f"w{width:<4} {mode:<9} beta{beta:<6} clean {np.mean(clean):.3f} occ {np.mean(occ):.3f} drop {np.mean(clean)-np.mean(occ):.3f} std {out['results'][f'{mode}_w{width}_beta{beta}']['noise_std_final']}")
    with open("/tmp/revival/infodrop_results.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
