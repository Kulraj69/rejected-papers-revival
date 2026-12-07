import numpy as np, gzip, json, time
def imgs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1,784)/255.0
def labs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=8)
Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:8000], labs('train-labels-idx1-ubyte.gz')[:8000]
Xval, yval = imgs('train-images-idx3-ubyte.gz')[8000:10000], labs('train-labels-idx1-ubyte.gz')[8000:10000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:1000], labs('t10k-labels-idx1-ubyte.gz')[:1000]
def train(beta, seed, epochs=12, bs=64, lr=0.1, hidden=256):
    rng=np.random.RandomState(seed)
    W1=rng.randn(784,hidden)*np.sqrt(2/784); b1=np.zeros(hidden)
    W2=rng.randn(hidden,10)*np.sqrt(2/hidden); b2=np.zeros(10)
    for ep in range(epochs):
        idx=rng.permutation(len(Xtr))
        for i in range(0,len(Xtr),bs):
            xb,yb=Xtr[idx[i:i+bs]],ytr[idx[i:i+bs]]
            h=np.maximum(0,xb@W1+b1); s=h@W2+b2; s-=s.max(1,keepdims=True)
            e=np.exp(s); p=e/e.sum(1,keepdims=True)
            oh=np.zeros_like(p); oh[np.arange(len(yb)),yb]=1
            H=-(p*np.log(p+1e-12)).sum(1,keepdims=True)
            ds=(p-oh)/len(yb)+beta*(p*(np.log(p+1e-12)+H))/len(yb)
            gW2,gb2=h.T@ds,ds.sum(0); dh=ds@W2.T; dh[h<=0]=0
            gW1,gb1=xb.T@dh,dh.sum(0)
            W2-=lr*gW2; b2-=lr*gb2; W1-=lr*gW1; b1-=lr*gb1
    return W1,b1,W2,b2
def logits(W1,b1,W2,b2,X):
    return np.maximum(0,X@W1+b1)@W2+b2
def probs(s,T=1.0):
    s=s/T; s-=s.max(1,keepdims=True); e=np.exp(s); return e/e.sum(1,keepdims=True)
def fit_T(sv,yv):
    # temperature scaling: 1D grid + refine
    bestT,bestN=1.0,1e18
    for T in np.linspace(0.5,5,91):
        p=probs(sv,T); nll=-(np.log(p[np.arange(len(yv)),yv]+1e-12)).mean()
        if nll<bestN: bestN,bestT=nll,T
    return bestT
def ece(p,y,bins=15):
    conf=p.max(1); pred=p.argmax(1); acc=(pred==y)
    e=0
    for lo in np.linspace(0,1,bins+1)[:-1]:
        m=(conf>=lo)&(conf<lo+1/bins)
        if m.sum()>5: e+=m.mean()*abs(acc[m].mean()-conf[m].mean())
    return e
def err_auc(conf,correct):
    # AUC of detecting errors: score = -conf (lower conf -> predicted error)
    score=-conf; order=np.argsort(score); ranks=np.empty(len(score)); ranks[order]=np.arange(len(score))
    pos=(~correct); npos=pos.sum(); nneg=len(pos)-npos
    return (ranks[pos].sum()-npos*(npos-1)/2)/(npos*nneg)
t0=time.time(); out={}
for beta in (0.0,0.5):
    runs=[]
    for seed in (0,1):
        W1,b1,W2,b2=train(beta,seed)
        sv= logits(W1,b1,W2,b2,Xval); st=logits(W1,b1,W2,b2,Xte)
        T=fit_T(sv,yval)
        p_raw=probs(st); p_ts=probs(st,T)
        correct=(p_raw.argmax(1)==yte)
        runs.append({
          'acc': round(float(correct.mean()),4),
          'err_conf_raw': round(float(p_raw.max(1)[~correct].mean()),4),
          'err_conf_tempscaled': round(float(p_ts.max(1)[~correct].mean()),4),
          'ece_raw': round(float(ece(p_raw,yte)),4),
          'ece_tempscaled': round(float(ece(p_ts,yte)),4),
          'err_detect_auc_raw': round(float(err_auc(p_raw.max(1),correct)),4),
          'err_detect_auc_tempscaled': round(float(err_auc(p_ts.max(1),correct)),4),
          'T': round(float(T),2)})
    out[str(beta)]=runs
    print(beta, runs, flush=True)
json.dump(out, open('confpen_posthoc_results.json','w'))
print('elapsed', round(time.time()-t0,1))
