import numpy as np, gzip, json, time
def imgs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1,784)/255.0
def labs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=8)
Xpool, ypool = imgs('train-images-idx3-ubyte.gz')[:10000], labs('train-labels-idx1-ubyte.gz')[:10000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:1000], labs('t10k-labels-idx1-ubyte.gz')[:1000]
def train(X,y,seed,epochs=6,hidden=128,lr=0.1,bs=32):
    rng=np.random.RandomState(seed)
    W1=rng.randn(784,hidden)*np.sqrt(2/784); b1=np.zeros(hidden)
    W2=rng.randn(hidden,10)*np.sqrt(2/hidden); b2=np.zeros(10)
    for ep in range(epochs):
        idx=rng.permutation(len(X))
        for i in range(0,len(X),bs):
            xb,yb=X[idx[i:i+bs]],y[idx[i:i+bs]]
            h=np.maximum(0,xb@W1+b1); s=h@W2+b2; s-=s.max(1,keepdims=True)
            e=np.exp(s); p=e/e.sum(1,keepdims=True)
            oh=np.zeros_like(p); oh[np.arange(len(yb)),yb]=1
            ds=(p-oh)/len(yb); gW2,gb2=h.T@ds,ds.sum(0)
            dh=ds@W2.T; dh[h<=0]=0; gW1,gb1=xb.T@dh,dh.sum(0)
            W2-=lr*gW2; b2-=lr*gb2; W1-=lr*gW1; b1-=lr*gb1
    return W1,b1,W2,b2
def predict_entropy(W1,b1,W2,b2,X):
    h=np.maximum(0,X@W1+b1); s=h@W2+b2; s-=s.max(1,keepdims=True)
    e=np.exp(s); p=e/e.sum(1,keepdims=True)
    return -(p*np.log(p+1e-12)).sum(1), p
def run(seed, mode, start=200, step=100, rounds=8):
    rng=np.random.RandomState(100+seed)
    perm=rng.permutation(len(Xpool))
    labeled=list(perm[:start]); unlabeled=list(perm[start:])
    hist=[]
    for r in range(rounds+1):
        W1,b1,W2,b2=train(Xpool[labeled],ypool[labeled],seed)
        _,pte=predict_entropy(W1,b1,W2,b2,Xte)
        hist.append((len(labeled), round(float((pte.argmax(1)==yte).mean()),4)))
        if r==rounds: break
        ent,_=predict_entropy(W1,b1,W2,b2,Xpool[unlabeled])
        if mode=='unc': pick=np.argsort(ent)[-step:]
        else: pick=rng.choice(len(unlabeled), step, replace=False)
        for j in sorted(pick, reverse=True): labeled.append(unlabeled.pop(j))
    return hist
t0=time.time(); out={}
for mode in ['rand','unc']:
    out[mode]=[run(s,mode) for s in (0,1)]
    print(mode, out[mode][0], flush=True)
json.dump(out, open('al_results.json','w'))
print('elapsed', round(time.time()-t0,1))
