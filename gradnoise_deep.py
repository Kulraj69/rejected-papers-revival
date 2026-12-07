import numpy as np, gzip, time, json
def imgs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1,784)/255.0
def labs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=8)
Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:8000], labs('train-labels-idx1-ubyte.gz')[:8000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:800], labs('t10k-labels-idx1-ubyte.gz')[:800]

def run(seed, use_noise, eta=0.3, gamma=0.55, epochs=10, bs=64, lr=0.1, depth=5, width=256):
    rng = np.random.RandomState(seed)
    dims = [784]+[width]*depth+[10]
    Ws = [rng.randn(dims[i],dims[i+1])*np.sqrt(2/dims[i]) for i in range(len(dims)-1)]
    bs_ = [np.zeros(dims[i+1]) for i in range(len(dims)-1)]
    t = 0
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            t += 1
            xb, yb = Xtr[idx[i:i+bs]], ytr[idx[i:i+bs]]
            acts = [xb]; hs=[]
            a = xb
            for W,b in zip(Ws[:-1],bs_[:-1]):
                h = a@W+b; hs.append(h); a = np.maximum(0,h); acts.append(a)
            s = acts[-1]@Ws[-1]+bs_[-1]; s -= s.max(1,keepdims=True)
            p = np.exp(s)/np.exp(s).sum(1,keepdims=True)
            oh = np.zeros_like(p); oh[np.arange(len(yb)),yb]=1
            d = (p-oh)/len(yb)
            grads_W=[None]*len(Ws); grads_b=[None]*len(bs_)
            grads_W[-1]=acts[-1].T@d; grads_b[-1]=d.sum(0)
            for l in range(len(Ws)-2,-1,-1):
                d = (d@Ws[l+1].T); d[hs[l]<=0]=0
                grads_W[l]=acts[l].T@d; grads_b[l]=d.sum(0)
            if use_noise:
                sig = eta/((1+t)**gamma)
                for g in grads_W+grads_b: g += rng.randn(*g.shape)*sig
            for l in range(len(Ws)):
                Ws[l]-=lr*grads_W[l]; bs_[l]-=lr*grads_b[l]
    a = Xte
    for W,b in zip(Ws[:-1],bs_[:-1]): a=np.maximum(0,a@W+b)
    pred=(a@Ws[-1]+bs_[-1]).argmax(1)
    return (pred==yte).mean()

t0=time.time()
res={}
for arm, un in [('deep_no_noise',False),('deep_grad_noise',True)]:
    accs=[run(s,un) for s in (0,1,2)]
    res[arm]=[float(a) for a in accs]
    print(f"{arm}: {[round(a,4) for a in accs]} mean={np.mean(accs):.4f}")
print(f"elapsed {time.time()-t0:.0f}s")
json.dump(res, open('gradnoise_deep_results.json','w'))
