import numpy as np, gzip, json, time
def imgs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1,784)/255.0
def labs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=8)
Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:8000], labs('train-labels-idx1-ubyte.gz')[:8000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:1000], labs('t10k-labels-idx1-ubyte.gz')[:1000]

def forward(W1,b1,W2,b2,xb):
    h = np.maximum(0, xb@W1+b1)
    s = h@W2+b2; s -= s.max(1,keepdims=True)
    e = np.exp(s); p = e/e.sum(1,keepdims=True)
    return h,p

def acc(W1,b1,W2,b2):
    _,p = forward(W1,b1,W2,b2,Xte)
    return (p.argmax(1)==yte).mean()

def run(seed, mode, keep=0.5, epochs=10, bs=64, lr=0.1, hidden=256, target=0.90):
    rng = np.random.RandomState(seed)
    W1 = rng.randn(784,hidden)*np.sqrt(2/784); b1 = np.zeros(hidden)
    W2 = rng.randn(hidden,10)*np.sqrt(2/hidden); b2 = np.zeros(10)
    samples_used = 0; reached_at = None; hist=[]
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            xb, yb = Xtr[idx[i:i+bs]], ytr[idx[i:i+bs]]
            h,p = forward(W1,b1,W2,b2,xb)
            if mode != 'all':
                loss = -(np.log(p[np.arange(len(yb)),yb]+1e-12))
                k = max(1,int(len(yb)*keep))
                if mode=='ndf':    sel = np.argsort(loss)[-k:]      # keep highest-loss (NDF essence)
                elif mode=='rand': sel = rng.choice(len(yb), k, replace=False)
                xb,yb = xb[sel], yb[sel]
                h,p = forward(W1,b1,W2,b2,xb)
            samples_used += len(yb)
            oh = np.zeros_like(p); oh[np.arange(len(yb)),yb]=1
            ds = (p-oh)/len(yb)
            gW2, gb2 = h.T@ds, ds.sum(0)
            dh = ds@W2.T; dh[h<=0]=0
            gW1, gb1 = xb.T@dh, dh.sum(0)
            W2 -= lr*gW2; b2 -= lr*gb2; W1 -= lr*gW1; b1 -= lr*gb1
        a = acc(W1,b1,W2,b2); hist.append(round(float(a),4))
        if reached_at is None and a>=target: reached_at = samples_used
    return {'samples_used': samples_used, 'reached_90_at': reached_at, 'final_acc': hist[-1], 'hist': hist}

t0=time.time()
out={}
for mode in ['all','rand','ndf']:
    out[mode]=[run(s,mode) for s in (0,1)]
    print(mode, [(r['reached_90_at'], r['final_acc']) for r in out[mode]], flush=True)
json.dump(out, open('ndf_results.json','w'))
print('elapsed', round(time.time()-t0,1))
