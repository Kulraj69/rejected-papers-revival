import numpy as np, gzip, time, json
def imgs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1,784)/255.0
def labs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=8)
Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:8000], labs('train-labels-idx1-ubyte.gz')[:8000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:1000], labs('t10k-labels-idx1-ubyte.gz')[:1000]

def run(seed, beta, epochs=12, bs=64, lr=0.1, hidden=256):
    # beta = confidence-penalty weight (paper: penalize low-entropy output)
    rng = np.random.RandomState(seed)
    W1 = rng.randn(784,hidden)*np.sqrt(2/784); b1 = np.zeros(hidden)
    W2 = rng.randn(hidden,10)*np.sqrt(2/hidden); b2 = np.zeros(10)
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            xb, yb = Xtr[idx[i:i+bs]], ytr[idx[i:i+bs]]
            h = np.maximum(0, xb@W1+b1)
            s = h@W2+b2; s -= s.max(1,keepdims=True)
            e = np.exp(s); p = e/e.sum(1,keepdims=True)
            oh = np.zeros_like(p); oh[np.arange(len(yb)),yb]=1
            # CE grad + beta * entropy-penalty grad: d(-H)/ds = p*(log p + H)
            H = -(p*np.log(p+1e-12)).sum(1,keepdims=True)
            ds = (p-oh)/len(yb) + beta*(p*(np.log(p+1e-12)+H))/len(yb)
            gW2, gb2 = h.T@ds, ds.sum(0)
            dh = ds@W2.T; dh[h<=0]=0
            gW1, gb1 = xb.T@dh, dh.sum(0)
            W1-=lr*gW1; b1-=lr*gb1; W2-=lr*gW2; b2-=lr*gb2
    h = np.maximum(0, Xte@W1+b1)
    s = h@W2+b2; s -= s.max(1,keepdims=True)
    e = np.exp(s); p = e/e.sum(1,keepdims=True)
    pred = p.argmax(1); acc = (pred==yte).mean()
    conf = p.max(1).mean()  # mean confidence; lower = less overconfident
    err_conf = p.max(1)[pred!=yte].mean() if (pred!=yte).any() else 0.0
    return acc, conf, err_conf

res={}
for beta in [0.0, 0.1, 0.5]:
    r=[run(s,beta) for s in (0,1,2)]
    accs=[x[0] for x in r]; confs=[x[1] for x in r]; econfs=[x[2] for x in r]
    res[str(beta)]={'acc':accs,'conf':confs,'err_conf':econfs}
    print(f"beta={beta}: acc={np.mean(accs):.4f} meanconf={np.mean(confs):.4f} err_conf={np.mean(econs if False else econfs):.4f}")
json.dump(res, open('confpen_results.json','w'))
