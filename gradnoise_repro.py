import numpy as np, gzip, urllib.request, os, time
base = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
for f in ['train-images-idx3-ubyte.gz','train-labels-idx1-ubyte.gz','t10k-images-idx3-ubyte.gz','t10k-labels-idx1-ubyte.gz']:
    if not os.path.exists(f): urllib.request.urlretrieve(base+f, f)
def imgs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1,784)/255.0
def labs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=8)
Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:4000], labs('train-labels-idx1-ubyte.gz')[:4000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:800], labs('t10k-labels-idx1-ubyte.gz')[:800]

def run(seed, use_noise, eta=0.4, gamma=0.55, epochs=15, bs=64, lr=0.05):
    rng = np.random.RandomState(seed)
    W1 = rng.randn(784,128)*np.sqrt(2/784); b1 = np.zeros(128)
    W2 = rng.randn(128,10)*np.sqrt(2/128); b2 = np.zeros(10)
    t = 0
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            t += 1
            xb, yb = Xtr[idx[i:i+bs]], ytr[idx[i:i+bs]]
            h = np.maximum(0, xb@W1+b1)
            s = h@W2+b2; s -= s.max(1,keepdims=True)
            p = np.exp(s)/np.exp(s).sum(1,keepdims=True)
            oh = np.zeros_like(p); oh[np.arange(len(yb)),yb]=1
            ds = (p-oh)/len(yb)
            gW2, gb2 = h.T@ds, ds.sum(0)
            dh = ds@W2.T; dh[h<=0]=0
            gW1, gb1 = xb.T@dh, dh.sum(0)
            if use_noise:
                sig = eta/((1+t)**gamma)
                for g in (gW1,gb1,gW2,gb2): g += rng.randn(*g.shape)*sig
            W1 -= lr*gW1; b1 -= lr*gb1; W2 -= lr*gW2; b2 -= lr*gb2
    h = np.maximum(0, Xte@W1+b1); pred = (h@W2+b2).argmax(1)
    return (pred==yte).mean()

t0=time.time()
res = {}
for arm, un in [('no_noise',False),('grad_noise',True)]:
    accs = [run(s, un) for s in (0,1,2)]
    res[arm] = accs
    print(f"{arm}: {[round(a,4) for a in accs]} mean={np.mean(accs):.4f}")
print(f"elapsed {time.time()-t0:.0f}s")
import json; json.dump(res, open('gradnoise_results.json','w'))
