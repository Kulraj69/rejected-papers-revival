import numpy as np, json, time
from functools import lru_cache
WIN=[(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
def winner(b):
    for a,c,d in WIN:
        if b[a]!=0 and b[a]==b[c]==b[d]: return b[a]
    return 0
@lru_cache(maxsize=None)
def outcome(bt, player):
    # minimax outcome for `player` to move: 1 win, 0 draw, -1 loss
    b=list(bt); w=winner(b)
    if w: return 1 if w==player else -1
    if 0 not in b: return 0
    vals=[]
    for i in range(9):
        if b[i]==0:
            nb=tuple(b[:i]+[player]+b[i+1:])
            vals.append(-outcome(nb, -player))
    return max(vals)
def concepts(b, player):
    # concepts never shown to the net
    def imm_win(pl):
        for i in range(9):
            if b[i]==0:
                nb=b[:i]+[pl]+b[i+1:]
                if winner(nb)==pl: return 1
        return 0
    own_threat = imm_win(player)
    opp_threat = imm_win(-player)
    center = 1 if b[4]==player else 0
    n_moves = sum(1 for v in b if v!=0)
    return own_threat, opp_threat, center, n_moves
# enumerate states reachable under any play, side to move = X perspective normalized
states=set()
def gen(bt, player):
    b=list(bt)
    if winner(b) or 0 not in b: return
    states.add((bt,player))
    for i in range(9):
        if b[i]==0:
            gen(tuple(b[:i]+[player]+b[i+1:]), -player)
gen((0,)*9, 1)
states=list(states)
print('states:', len(states))
rng=np.random.RandomState(0); rng.shuffle(states)
X=np.zeros((len(states),27)); y=np.zeros(len(states),int); C=np.zeros((len(states),4),int)
for j,(bt,player) in enumerate(states):
    for i,v in enumerate(bt):
        X[j, i*3 + (0 if v==player else (1 if v==-player else 2))]=1  # channels: own, opp, empty
    y[j]=outcome(bt,player)+1  # 0 loss,1 draw,2 win
    oc,ot,ce,nm = concepts(list(bt),player)
    C[j]=[oc,ot,ce,nm]
n=len(states); ntr=int(n*0.7)
Xtr,Xte,ytr,yte=X[:ntr],X[ntr:],y[:ntr],y[ntr:]
Ctr,Cte=C[:ntr],C[ntr:]
# MLP 27->128->3
W1=rng.randn(27,128)*np.sqrt(2/27); b1=np.zeros(128)
W2=rng.randn(128,3)*np.sqrt(2/128); b2=np.zeros(3)
lr=0.05; bs=64
for ep in range(60):
    idx=rng.permutation(ntr)
    for i in range(0,ntr,bs):
        xb,yb=Xtr[idx[i:i+bs]],ytr[idx[i:i+bs]]
        h=np.maximum(0,xb@W1+b1); s=h@W2+b2; s-=s.max(1,keepdims=True)
        e=np.exp(s); p=e/e.sum(1,keepdims=True)
        oh=np.zeros_like(p); oh[np.arange(len(yb)),yb]=1
        ds=(p-oh)/len(yb); gW2,gb2=h.T@ds,ds.sum(0)
        dh=ds@W2.T; dh[h<=0]=0; gW1,gb1=xb.T@dh,dh.sum(0)
        W2-=lr*gW2; b2-=lr*gb2; W1-=lr*gW1; b1-=lr*gb1
def hid(Xx): return np.maximum(0,Xx@W1+b1)
acc=( (hid(Xte)@W2+b2).argmax(1)==yte ).mean()
# linear probes (least squares -> argmax) from hidden to each concept
res={'states':n,'outcome_acc':round(float(acc),4),'probes':{}}
names=['own_immediate_win','opp_threat','center_own','n_moves']
for k in range(4):
    Htr=np.hstack([hid(Xtr),np.ones((ntr,1))])
    Hte=np.hstack([hid(Xte),np.ones((n-ntr,1))])
    ttr=Ctr[:,k]; tte=Cte[:,k]
    if len(np.unique(ttr))<2: res['probes'][names[k]]='degenerate'; continue
    T=np.zeros((ntr,int(ttr.max())+1)); T[np.arange(ntr),ttr]=1
    Wp=np.linalg.lstsq(Htr,T,rcond=None)[0]
    pa=(Hte@Wp).argmax(1)==tte
    chance=max(np.bincount(tte))/len(tte)
    res['probes'][names[k]]={'probe_acc':round(float(pa.mean()),4),'chance':round(float(chance),4)}
json.dump(res,open('ttt_results.json','w'))
print(json.dumps(res,indent=1))
