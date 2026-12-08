# Prototypical Networks for Few-shot Learning (Snell/Swersky/Zemel, rejected ICLR 2017)
# CPU-numpy replication on MNIST: episodic training of a small MLP embedding,
# 5-way 1-shot and 5-shot, unseen test classes (digits 5-9), vs pixel-space baselines.
# The paper used Omniglot/mini-ImageNet; this is a small-scale regime check of the core claim:
# distance-to-class-prototype in a learned embedding beats per-point matching.

import gzip, json, struct
import numpy as np

def load_idx(path):
    with gzip.open(path, 'rb') as f:
        magic, n = struct.unpack('>II', f.read(8))
        if magic == 2051:
            r, c = struct.unpack('>II', f.read(8))
            return np.frombuffer(f.read(), np.uint8).reshape(n, r * c) / 255.0
        return np.frombuffer(f.read(), np.uint8)

Xtr = load_idx('train-images-idx3-ubyte.gz'); ytr = load_idx('train-labels-idx1-ubyte.gz')
Xte = load_idx('t10k-images-idx3-ubyte.gz'); yte = load_idx('t10k-labels-idx1-ubyte.gz')

TRAIN_CLASSES = [0, 1, 2, 3, 4]
TEST_CLASSES = [5, 6, 7, 8, 9]

def by_class(X, y, classes):
    return {c: X[y == c] for c in classes}

train_pool = by_class(Xtr, ytr, TRAIN_CLASSES)
test_pool = by_class(Xte, yte, TEST_CLASSES)

DIN, H, DEMB = 784, 128, 64

def init_params(rng):
    return {
        'W1': rng.randn(DIN, H) * np.sqrt(2.0 / DIN), 'b1': np.zeros(H),
        'W2': rng.randn(H, DEMB) * np.sqrt(2.0 / H), 'b2': np.zeros(DEMB),
    }

def embed(p, X):
    z1 = X @ p['W1'] + p['b1']
    a1 = np.maximum(z1, 0)
    z2 = a1 @ p['W2'] + p['b2']
    return z2, (X, z1, a1)

def episode(pool, classes, k, q, rng):
    cs = rng.choice(classes, size=len(classes), replace=False)
    S, Q, yQ = [], [], []
    for i, c in enumerate(cs):
        idx = rng.choice(len(pool[c]), size=k + q, replace=False)
        S.append(pool[c][idx[:k]])
        Q.append(pool[c][idx[k:]])
        yQ += [i] * q
    return np.concatenate(S), cs, np.concatenate(Q), np.array(yQ)

def proto_logits(p, S, Q, k, nway):
    es, _ = embed(p, S)
    eq, cq = embed(p, Q)
    protos = es.reshape(nway, k, -1).mean(axis=1)
    d2 = ((eq[:, None, :] - protos[None, :, :]) ** 2).sum(-1)
    return -d2, (protos, es, eq, cq)

def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def train(shots, n_episodes, seed, lr=1e-3, q=5):
    rng = np.random.RandomState(seed)
    p = init_params(rng)
    m = {k2: np.zeros_like(v) for k2, v in p.items()}
    v = {k2: np.zeros_like(v) for k2, v in p.items()}
    nway = len(TRAIN_CLASSES)
    for t in range(1, n_episodes + 1):
        S, _, Q, yQ = episode(train_pool, TRAIN_CLASSES, shots, q, rng)
        logits, (protos, es, eq, cq) = proto_logits(p, S, Q, shots, nway)
        pr = softmax(logits)
        loss = -np.log(pr[np.arange(len(yQ)), yQ] + 1e-12).mean()
        dlog = pr
        dlog[np.arange(len(yQ)), yQ] -= 1
        dlog /= len(yQ)
        # backprop through squared-distance and mean-prototype
        dd2 = -dlog  # d loss / d(-d2) = dlog
        deq = np.zeros_like(eq)
        dprotos = np.zeros_like(protos)
        for i in range(len(eq)):
            for j in range(nway):
                diff = eq[i] - protos[j]
                deq[i] += dd2[i, j] * 2 * diff
                dprotos[j] -= dd2[i, j] * 2 * diff
        des = np.repeat(dprotos / shots, shots, axis=0)
        Xq, z1q, a1q = cq
        dz2 = deq
        dW2 = a1q.T @ dz2; db2 = dz2.sum(0)
        da1 = dz2 @ p['W2'].T
        dz1 = da1 * (z1q > 0)
        dW1 = Xq.T @ dz1; db1 = dz1.sum(0)
        # support embeddings (same weights)
        Xs, z1s, a1s = None, None, None
        es_c, (Xs, z1s, a1s) = embed(p, S)
        dz2s = des
        dW2 += a1s.T @ dz2s; db2 += dz2s.sum(0)
        da1s = dz2s @ p['W2'].T
        dz1s = da1s * (z1s > 0)
        dW1 += Xs.T @ dz1s; db1 += dz1s.sum(0)
        grads = {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}
        b1_, b2_ = 0.9, 0.999
        for k2 in p:
            m[k2] = b1_ * m[k2] + (1 - b1_) * grads[k2]
            v[k2] = b2_ * v[k2] + (1 - b2_) * grads[k2] ** 2
            mh = m[k2] / (1 - b1_ ** t); vh = v[k2] / (1 - b2_ ** t)
            p[k2] -= lr * mh / (np.sqrt(vh) + 1e-8)
    return p

def evaluate(p, shots, n_episodes, seed, q=5):
    rng = np.random.RandomState(seed)
    nway = len(TEST_CLASSES)
    correct = nn_correct = proto_px_correct = total = 0
    for _ in range(n_episodes):
        S, cs, Q, yQ = episode(test_pool, TEST_CLASSES, shots, q, rng)
        logits, _ = proto_logits(p, S, Q, shots, nway)
        correct += (logits.argmax(1) == yQ).sum()
        # pixel 1-NN baseline (nearest support point)
        d = ((Q[:, None, :] - np.concatenate([S])[None, :, :]) ** 2).sum(-1)
        nn_lab = (np.repeat(np.arange(nway), shots))[d.argmin(1)]
        nn_correct += (nn_lab == yQ).sum()
        # pixel prototype baseline
        protos_px = S.reshape(nway, shots, -1).mean(1)
        dpx = ((Q[:, None, :] - protos_px[None, :, :]) ** 2).sum(-1)
        proto_px_correct += (dpx.argmin(1) == yQ).sum()
        total += len(yQ)
    return correct / total, nn_correct / total, proto_px_correct / total

results = {}
for shots in (1, 5):
    accs, accs_nn, accs_px = [], [], []
    for seed in (0, 1, 2):
        p = train(shots, n_episodes=6000, seed=seed)
        a, an, ap = evaluate(p, shots, n_episodes=400, seed=1000 + seed)
        accs.append(round(a, 4)); accs_nn.append(round(an, 4)); accs_px.append(round(ap, 4))
    results[str(shots)] = {
        'protonet_acc': accs,
        'pixel_1nn_acc': accs_nn,
        'pixel_prototype_acc': accs_px,
    }
    print(shots, '-shot protonet', accs, 'pixel-1nn', accs_nn, 'pixel-proto', accs_px)

meta = {'train_classes': TRAIN_CLASSES, 'test_classes': TEST_CLASSES,
        'episodes_train': 2000, 'episodes_eval': 400, 'query_per_class': 5,
        'embedding': '784-128-64 ReLU MLP, Adam 1e-3', 'seeds': [0, 1, 2]}
results['meta'] = meta
json.dump(results, open('protonet_results.json', 'w'), indent=1)
print(json.dumps(results, indent=1))
