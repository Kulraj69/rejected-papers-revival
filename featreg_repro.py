# Replication: "An Analysis of Feature Regularization for Low-shot Learning" (rejected ICLR 2017, PeerRead #750)
# Claim tested: feature-penalty regularization (feature-norm penalty / centering penalty) improves
# low-shot transfer to novel classes; the paper ties the benefit to a "centering effect".
# CPU-only numpy, MNIST base classes 0-4 train, novel classes 5-9 low-shot eval. Honest fixed-seed runs.
import numpy as np, gzip, json, time
def imgs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1,784)/255.0
def labs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=8)
Xtr_all, ytr_all = imgs('train-images-idx3-ubyte.gz'), labs('train-labels-idx1-ubyte.gz')
base = ytr_all < 5
Xtr, ytr = Xtr_all[base][:12000], ytr_all[base][:12000]
Xte_all, yte_all = imgs('t10k-images-idx3-ubyte.gz'), labs('t10k-labels-idx1-ubyte.gz')
nov = yte_all >= 5
Xnov, ynov = Xte_all[nov], yte_all[nov]  # novel-class pool for episodes

D, H, E = 784, 128, 64
def train(seed, mode, lam=1e-3, epochs=10, bs=64, lr=0.1):
    # mode: 'none' | 'norm' (lam * ||f||^2) | 'center' (lam * ||f - batch class mean||^2)
    rng = np.random.RandomState(seed)
    W1 = rng.randn(D,H)*np.sqrt(2/D); b1 = np.zeros(H)
    W2 = rng.randn(H,E)*np.sqrt(2/H); b2 = np.zeros(E)
    W3 = rng.randn(E,5)*np.sqrt(2/E); b3 = np.zeros(5)
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            xb, yb = Xtr[idx[i:i+bs]], ytr[idx[i:i+bs]]
            h = np.maximum(0, xb@W1+b1)
            f = h@W2+b2
            s = f@W3+b3; s -= s.max(1,keepdims=True)
            e = np.exp(s); p = e/e.sum(1,keepdims=True)
            oh = np.zeros_like(p); oh[np.arange(len(yb)),yb]=1
            n = len(yb)
            ds = (p-oh)/n
            df = ds@W3.T
            if mode=='norm':
                df += 2*lam*f/n
            elif mode=='center':
                means = np.zeros_like(f)
                for c in range(5):
                    m = yb==c
                    if m.any(): means[m] = f[m].mean(0)
                df += 2*lam*(f-means)/n
            gW3, gb3 = f.T@ds, ds.sum(0)
            dh = df@W2.T; dh[h<=0]=0
            gW2, gb2 = h.T@df, df.sum(0)
            gW1, gb1 = xb.T@dh, dh.sum(0)
            for W,g in ((W1,gW1),(b1,gb1),(W2,gW2),(b2,gb2),(W3,gW3),(b3,gb3)): W -= lr*g
    return W1,b1,W2,b2

def embed(W1,b1,W2,b2,X):
    return np.maximum(0, X@W1+b1)@W2+b2

def lowshot(F, Y, k, episodes, rng):
    accs=[]
    for ep in range(episodes):
        cents = np.zeros((5, F.shape[1])); rest_X=[]; rest_y=[]
        for ci,c in enumerate(range(5,10)):
            pool = np.where(Y==c)[0]
            pick = rng.choice(pool, k+25, replace=False)
            cents[ci] = F[pick[:k]].mean(0)
            rest_X.append(F[pick[k:]]); rest_y.append(np.full(25, ci))
        Q = np.vstack(rest_X); qy = np.concatenate(rest_y)
        d = ((Q[:,None,:]-cents[None,:,:])**2).sum(2)
        accs.append((d.argmin(1)==qy).mean())
    return float(np.mean(accs)), float(np.std(accs))

t0=time.time(); res={}
for mode in ['none','norm','center']:
    accs1, accs5, ratios, fnorms = [], [], [], []
    for seed in (0,1,2):
        W1,b1,W2,b2 = train(seed, mode)
        rng = np.random.RandomState(100+seed)
        F = embed(W1,b1,W2,b2, Xnov)
        a1,_ = lowshot(F, ynov, 1, 50, rng)
        a5,_ = lowshot(F, ynov, 5, 50, rng)
        accs1.append(a1); accs5.append(a5)
        # centering effect: within-class / between-class variance ratio on base classes
        Fb = embed(W1,b1,W2,b2, Xtr[:3000]); yb3 = ytr[:3000]
        gm = Fb.mean(0)
        betw = np.mean([((Fb[yb3==c].mean(0)-gm)**2).sum() for c in range(5)])
        withi = np.mean([((Fb[yb3==c]-Fb[yb3==c].mean(0))**2).sum() for c in range(5)])
        ratios.append(float(withi/betw)); fnorms.append(float((Fb**2).sum(1).mean()))
    res[mode] = {'one_shot_acc':[round(a,4) for a in accs1], 'five_shot_acc':[round(a,4) for a in accs5],
                 'within_between_var_ratio':[round(r,3) for r in ratios], 'mean_feature_sqnorm':[round(x,2) for x in fnorms]}
res['meta']={'paper':'An Analysis of Feature Regularization for Low-shot Learning (rejected ICLR 2017)',
             'setup':'MLP 784-128-64 embed, MNIST base 0-4 train (12k), novel 5-9 nearest-class-mean episodes (50 eps, test 25/class)',
             'lam':1e-3,'seeds':[0,1,2],'runtime_s':round(time.time()-t0,1)}
json.dump(res, open('featreg_results.json','w'), indent=1)
print(json.dumps(res, indent=1))
