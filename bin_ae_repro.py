"""Row 15: Optimal Binary Autoencoding with Pairwise Correlations (rejected ICLR 2017).

Paper claim: learning a binary autoencoder can be posed as a biconvex problem
over the pairwise correlations between encoded and decoded bits, and among all
algorithms that use that information theirs finds the autoencoder with
worst-case optimal reconstruction loss. The optimal decoder is a single layer
emerging from minimax loss minimisation, learned by convex optimisation.

CPU/numpy replication at small scale, and a simplified one - stated plainly:
  - Data: MNIST binarised at 0.5, flattened 784 bits, 8k train / 1k test.
  - Codes: k bits, sign(.) activations with a straight-through estimator for
    the encoder gradient.
  - Arm A (joint SGD): both encoder and decoder trained by straight-through SGD.
  - Arm B (alternating / correlation fit): the decoder is re-fit in closed form
    from the pairwise correlations between codes and inputs (least squares on
    the correlation matrix, which is the convex step in the paper's scheme),
    then the encoder takes a straight-through step against that decoder; the two
    steps alternate for 20 rounds.
  - We do NOT implement the minimax objective itself, so this tests whether the
    correlation-based convex decoder step buys anything over joint SGD, not
    whether the paper's worst-case guarantee holds.
Metric: bit error rate on held-out images.
"""
import numpy as np, gzip, json, time


def imgs(f):
    with gzip.open(f) as g:
        return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1, 784) / 255.0


# map pixels to {-1,+1} so that the sign decoder and the target live in the same space
Xtr = np.where(imgs('train-images-idx3-ubyte.gz')[:8000] > 0.5, 1.0, -1.0)
Xte = np.where(imgs('t10k-images-idx3-ubyte.gz')[:1000] > 0.5, 1.0, -1.0)


def sign_ste(x):
    """Forward sign, backward identity (straight-through)."""
    return np.where(x >= 0, 1.0, -1.0)


def encode(X, W1):
    return sign_ste(X @ W1)


def bit_error(X, Z, W2):
    rec = sign_ste(Z @ W2)
    return float((rec != X).mean())


def arm_joint(seed, k, epochs=15, lr=0.05, bs=128):
    rng = np.random.RandomState(seed)
    W1 = rng.randn(784, k) * np.sqrt(1 / 784)
    W2 = rng.randn(k, 784) * np.sqrt(1 / k)
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr) - bs + 1, bs):
            xb = Xtr[idx[i:i + bs]]
            Z = encode(xb, W1)
            rec = sign_ste(Z @ W2)
            # straight-through gradients of 0.5 * ||rec - x||^2 w.r.t. pre-activations
            d_rec = (rec - xb) / len(xb)
            gW2 = Z.T @ d_rec
            d_pre = d_rec @ W2.T
            gW1 = xb.T @ d_pre
            W2 -= lr * gW2
            W1 -= lr * gW1
    Z = encode(Xte, W1)
    return bit_error(Xte, Z, W2)


def arm_correlation(seed, k, rounds=20, inner_steps=40, lr=0.05, bs=128):
    rng = np.random.RandomState(seed)
    W1 = rng.randn(784, k) * np.sqrt(1 / 784)
    W2 = np.zeros((k, 784))
    for r in range(rounds):
        # convex step: closed-form least squares decoder from pairwise correlations
        Z = encode(Xtr, W1)                       # (n, k) in {-1,1}
        # solve Z W2 ~ X in least squares; ridge for stability
        A = Z.T @ Z + 1e-3 * np.eye(k)
        W2 = np.linalg.solve(A, Z.T @ Xtr)
        # encoder step against the optimal decoder
        for _ in range(inner_steps):
            idx = rng.permutation(len(Xtr))[:bs]
            xb = Xtr[idx]
            Zb = encode(xb, W1)
            rec = sign_ste(Zb @ W2)
            d_rec = (rec - xb) / len(xb)
            d_pre = d_rec @ W2.T
            W1 -= lr * (xb.T @ d_pre)
    # final decoder fitted on the full training codes, as the scheme prescribes
    Ztr = encode(Xtr, W1)
    A = Ztr.T @ Ztr + 1e-3 * np.eye(k)
    W2 = np.linalg.solve(A, Ztr.T @ Xtr)
    Z = encode(Xte, W1)
    return bit_error(Xte, Z, W2)


if __name__ == '__main__':
    t0 = time.time()
    out = {}
    for k in (16, 32, 64):
        joint = [arm_joint(s, k) for s in (0, 1, 2)]
        corr = [arm_correlation(s, k) for s in (0, 1, 2)]
        out[k] = {
            'joint': joint, 'joint_mean': float(np.mean(joint)),
            'correlation': corr, 'correlation_mean': float(np.mean(corr)),
            'delta': float(np.mean(corr) - np.mean(joint)),
        }
        print(k, out[k]['joint_mean'], out[k]['correlation_mean'], out[k]['delta'], flush=True)
    out['runtime_sec'] = round(time.time() - t0, 1)
    json.dump(out, open('bin_ae_results.json', 'w'), indent=1)
    print(json.dumps({str(k): v for k, v in out.items() if isinstance(v, dict)}, indent=1))
