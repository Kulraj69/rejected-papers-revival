# Replication: "Low-rank passthrough neural networks" (rejected ICLR 2017, PeerRead #594)
# Claim tested: passthrough (residual) networks let state size be decoupled from parameter count -
# low-rank and low-rank+diagonal block transitions match full-rank with far fewer parameters.
# Setting the paper names: intrinsic depth dimension, ResNet-style blocks.
# Deep residual MLP (20 blocks, width 64) on MNIST, CPU numpy, Adam, fixed seeds. Honest numbers.
import numpy as np, gzip, json, time
def imgs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=16).reshape(-1,784)/255.0
def labs(f):
    with gzip.open(f) as g: return np.frombuffer(g.read(), np.uint8, offset=8)
Xtr, ytr = imgs('train-images-idx3-ubyte.gz')[:8000], labs('train-labels-idx1-ubyte.gz')[:8000]
Xte, yte = imgs('t10k-images-idx3-ubyte.gz')[:1000], labs('t10k-labels-idx1-ubyte.gz')[:1000]
D, N, B, R = 784, 64, 20, 8

def run(seed, variant, epochs=8, bs=64, lr=0.005):
    rng = np.random.RandomState(seed)
    params = {'Win': rng.randn(D,N)*np.sqrt(2/D), 'bin': np.zeros(N),
              'Wout': rng.randn(N,10)*np.sqrt(2/N), 'bout': np.zeros(10)}
    for bidx in range(B):
        if variant=='full':
            params[f'W{bidx}'] = rng.randn(N,N)*np.sqrt(2/N)
        elif variant=='lowrank':
            params[f'U{bidx}'] = rng.randn(N,R)*np.sqrt(2/N)
            params[f'V{bidx}'] = rng.randn(N,R)*np.sqrt(2/N)
        else:
            params[f'U{bidx}'] = rng.randn(N,R)*np.sqrt(2/N)
            params[f'V{bidx}'] = rng.randn(N,R)*np.sqrt(2/N)
            params[f'd{bidx}'] = np.zeros(N)
        params[f'c{bidx}'] = np.zeros(N)
    trans_params = sum(params[k].size for k in params if k[0] in 'WUVd' and k not in ('Win','Wout'))
    mom = {k: np.zeros_like(v) for k,v in params.items()}
    vel = {k: np.zeros_like(v) for k,v in params.items()}
    b1,b2,eps = 0.9,0.999,1e-8; t_adam = 0
    def blockW(bidx):
        if variant=='full': return params[f'W{bidx}']
        w = params[f'U{bidx}']@params[f'V{bidx}'].T
        if variant=='lowrankdiag': w = w + np.diag(params[f'd{bidx}'])
        return w
    def adam(k,g):
        mom[k] = b1*mom[k]+(1-b1)*g; vel[k] = b2*vel[k]+(1-b2)*g*g
        mh = mom[k]/(1-b1**t_adam); vh = vel[k]/(1-b2**t_adam)
        params[k] -= lr*mh/(np.sqrt(vh)+eps)
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), bs):
            t_adam += 1
            xb, yb = Xtr[idx[i:i+bs]], ytr[idx[i:i+bs]]
            n = len(yb)
            hs = [xb@params['Win']+params['bin']]; ths = []
            for bidx in range(B):
                th = np.tanh(hs[-1]@blockW(bidx)+params[f'c{bidx}'])
                ths.append(th); hs.append(hs[-1]+th)
            s = hs[-1]@params['Wout']+params['bout']; s -= s.max(1,keepdims=True)
            e = np.exp(s); p = e/e.sum(1,keepdims=True)
            oh = np.zeros_like(p); oh[np.arange(n),yb]=1
            ds = (p-oh)/n
            adam('Wout', hs[-1].T@ds); adam('bout', ds.sum(0))
            dh = ds@params['Wout'].T
            for bidx in reversed(range(B)):
                dz = dh*(1-ths[bidx]**2)
                dW = hs[bidx].T@dz
                adam(f'c{bidx}', dz.sum(0))
                if variant=='full':
                    adam(f'W{bidx}', dW)
                else:
                    adam(f'U{bidx}', dW@params[f'V{bidx}']); adam(f'V{bidx}', dW.T@params[f'U{bidx}'])
                    if variant=='lowrankdiag': adam(f'd{bidx}', np.diag(dW))
                dh = dh + dz@blockW(bidx).T
            adam('Win', xb.T@dh); adam('bin', dh.sum(0))
    hs = Xte@params['Win']+params['bin']
    for bidx in range(B): hs = hs + np.tanh(hs@blockW(bidx)+params[f'c{bidx}'])
    s = hs@params['Wout']+params['bout']
    acc = float((s.argmax(1)==yte).mean())
    return {'test_acc': round(acc,4), 'transition_params': int(trans_params)}

t0=time.time(); res={}
for variant in ['full','lowrank','lowrankdiag']:
    runs = [run(s, variant) for s in (0,1,2)]
    res[variant] = {'runs': runs, 'mean_acc': round(float(np.mean([r['test_acc'] for r in runs])),4)}
res['meta'] = {'paper':'Low-rank passthrough neural networks (rejected ICLR 2017)',
  'setup':'residual MLP: 20 blocks h = h + tanh(hW + c), width 64, MNIST 8k/1k, Adam lr 0.005, 8 epochs, full 64x64 vs rank-8 UV^T vs rank-8+diagonal block transitions',
  'seeds':[0,1,2],'runtime_s': round(time.time()-t0,1)}
json.dump(res, open('lrpt_results.json','w'), indent=1)
print(json.dumps(res, indent=1))
