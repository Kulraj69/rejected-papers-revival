import numpy as np, json, time
rng=np.random.RandomState(0)
# synthetic 32x32 shapes: factors shape(2), scale(3), posx(6), posy(6)
S=32
def render(shape,scale,px,py):
    img=np.zeros((S,S))
    r=3+scale*2
    yy,xx=np.mgrid[0:S,0:S]
    cy,cx=4+px*4.8, 4+py*4.8
    if shape==0: mask=(np.abs(xx-cx)<=r)&(np.abs(yy-cy)<=r)
    else: mask=((xx-cx)**2+(yy-cy)**2)<=r*r
    img[mask]=1.0
    return img.reshape(-1)
combos=[(s,sc,px,py) for s in range(2) for sc in range(3) for px in range(6) for py in range(6)]
X=np.stack([render(*c)+0.05*rng.randn(S*S) for c in combos for _ in range(3)])
F=np.array([list(c) for c in combos for _ in range(3)])
X=np.clip(X,0,1); n=len(X); print('data',n)
def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-15,15)))
def train_vae(beta, latent=8, hidden=128, epochs=200, bs=64, lr=0.005, seed=0):
    r=np.random.RandomState(seed)
    d=S*S
    W1=r.randn(d,hidden)*np.sqrt(2/d); b1=np.zeros(hidden)
    Wm=r.randn(hidden,latent)*np.sqrt(2/hidden); bm=np.zeros(latent)
    Ws=r.randn(hidden,latent)*np.sqrt(2/hidden); bs_=np.zeros(latent)
    W3=r.randn(latent,hidden)*np.sqrt(2/latent); b3=np.zeros(hidden)
    W4=r.randn(hidden,d)*np.sqrt(2/hidden); b4=np.zeros(d)
    params=[W1,b1,Wm,bm,Ws,bs_,W3,b3,W4,b4]
    for ep in range(epochs):
        idx=r.permutation(n)
        for i in range(0,n,bs):
            xb=X[idx[i:i+bs]]
            h1=np.maximum(0,xb@W1+b1)
            mu=h1@Wm+bm; ls=h1@Ws+bs_; ls=np.clip(ls,-6,2)
            eps=r.randn(len(xb),latent); z=mu+eps*np.exp(0.5*ls)
            h3=np.maximum(0,z@W3+b3); xr=sigmoid(h3@W4+b4)
            # grads: BCE recon + beta*KL (reparam, analytic-ish backprop)
            dxr=(xr-xb)/(len(xb)*1.0)
            gW4=h3.T@dxr; gb4=dxr.sum(0)
            dh3=dxr@W4.T; dh3[h3<=0]=0
            gW3=z.T@dh3; gb3=dh3.sum(0)
            dz=dh3@W3.T
            dmu=dz + beta*mu/len(xb)
            dls=dz*eps*0.5*np.exp(0.5*ls) + beta*0.5*(np.exp(ls)-1)/len(xb)
            gWm=h1.T@dmu; gbm=dmu.sum(0); gWs=h1.T@dls; gbs=dls.sum(0)
            dh1=(dmu@Wm.T + dls@Ws.T); dh1[h1<=0]=0
            gW1=xb.T@dh1; gb1=dh1.sum(0)
            grads=[gW1,gb1,gWm,gbm,gWs,gbs,gW3,gb3,gW4,gb4]
            gn=np.sqrt(sum(float((g*g).sum()) for g in grads))
            if gn>5.0:
                grads=[g*5.0/gn for g in grads]
            for p,g in zip(params,grads): p-=lr*g
    h1=np.maximum(0,X@W1+b1); Z=h1@Wm+bm
    return Z
def disent_metric(Z,F):
    # for each factor: best single-latent |corr| (regression-style) minus 2nd best; avg gap
    gaps=[]; accs=[]
    for k in range(F.shape[1]):
        f=F[:,k].astype(float)
        if f.std()<1e-9: continue
        cors=np.array([abs(np.corrcoef(Z[:,j],f)[0,1]) if Z[:,j].std()>1e-6 else 0 for j in range(Z.shape[1])])
        cors=np.sort(np.nan_to_num(cors))[::-1]
        gaps.append(float(cors[0]-cors[1])); accs.append(float(cors[0]))
    return round(float(np.mean(gaps)),4), round(float(np.mean(accs)),4)
t0=time.time(); out={}
for beta in (0.5,1.0,4.0):
    Z=train_vae(beta)
    out[str(beta)]={'gap':disent_metric(Z,F)[0],'informativeness':disent_metric(Z,F)[1],'latent_std':[round(float(s),3) for s in Z.std(0)]}
    print(beta, out[str(beta)], flush=True)
json.dump(out, open('disent_results.json','w'))
print('elapsed', round(time.time()-t0,1))
