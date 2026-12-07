import numpy as np, json, time
# Connect Four scaling test of the tic-tac-toe weak-supervision result.
# Positions from random playouts; label = final game outcome from side-to-move view (weak supervision).
ROWS,COLS=6,7
def drop(b,c,p):
    for r in range(ROWS-1,-1,-1):
        if b[r,c]==0: b[r,c]=p; return True
    return False
def winner(b):
    for r in range(ROWS):
        for c in range(COLS):
            p=b[r,c]
            if p==0: continue
            for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
                rr,cc=r+3*dr,c+3*dc
                if 0<=rr<ROWS and 0<=cc<COLS and all(b[r+i*dr,c+i*dc]==p for i in range(4)): return p
    return 0
def full(b): return all(b[0,c]!=0 for c in range(COLS))
def gen_game(rng):
    b=np.zeros((ROWS,COLS),int); snaps=[]; p=1
    while True:
        moves=[c for c in range(COLS) if b[0,c]==0]
        if not moves: out=0; break
        c=moves[rng.integers(len(moves))]
        drop(b,c,p)
        w=winner(b)
        if w: out=w; break
        # snapshot AFTER move, next player to move
        snaps.append((b.copy(),-p))
        p=-p
    data=[]
    for bd,pm in snaps:
        data.append((bd,pm,out))
    return data
rng=np.random.default_rng(0)
games=set(); data=[]
while len(data)<6000:
    for bd,pm,out in gen_game(rng):
        key=(bd.tobytes(),pm)
        if key in games: continue
        games.add(key); data.append((bd,pm,out))
print('positions',len(data))
def imm_win(b,p):
    for c in range(COLS):
        if b[0,c]!=0: continue
        bb=b.copy(); drop(bb,c,p)
        if winner(bb)==p: return 1
    return 0
X=np.zeros((len(data),2,ROWS,COLS)); y=np.zeros(len(data),int); C=np.zeros((len(data),3),int)
for j,(bd,pm,out) in enumerate(data):
    X[j,0]=(bd==pm); X[j,1]=(bd==-pm)
    y[j]= 0 if out==pm else (2 if out==-pm else 1)  # loss/draw/win for side to move
    C[j]=[imm_win(bd,pm), imm_win(bd,-pm), int((bd!=0).sum())]
n=len(X); ntr=int(n*0.7)
Xf=X.reshape(n,-1)
Xtr,Xte,ytr,yte=Xf[:ntr],Xf[ntr:],y[:ntr],y[ntr:]
Ctr,Cte=C[:ntr],C[ntr:]
r=np.random.RandomState(0)
W1=r.randn(84,128)*np.sqrt(2/84); b1=np.zeros(128)
W2=r.randn(128,3)*np.sqrt(2/128); b2=np.zeros(3)
lr=0.05; bs=64
for ep in range(40):
    idx=r.permutation(ntr)
    for i in range(0,ntr,bs):
        xb,yb=Xtr[idx[i:i+bs]],ytr[idx[i:i+bs]]
        h=np.maximum(0,xb@W1+b1); s=h@W2+b2; s-=s.max(1,keepdims=True)
        e=np.exp(s); p=e/e.sum(1,keepdims=True)
        oh=np.zeros_like(p); oh[np.arange(len(yb)),yb]=1
        ds=(p-oh)/len(yb); gW2,gb2=h.T@ds,ds.sum(0)
        dh=ds@W2.T; dh[h<=0]=0; gW1,gb1=xb.T@dh,dh.sum(0)
        W2-=lr*gW2; b2-=lr*gb2; W1-=lr*gW1; b1-=lr*gb1
def hid(Xx): return np.maximum(0,Xx@W1+b1)
acc=((hid(Xte)@W2+b2).argmax(1)==yte).mean()
res={'positions':n,'outcome_acc':round(float(acc),4),'probes':{}}
names=['own_immediate_win','opp_threat','pieces_played']
for k in range(3):
    Htr=np.hstack([hid(Xtr),np.ones((ntr,1))]); Hte=np.hstack([hid(Xte),np.ones((n-ntr,1))])
    ttr,tte=Ctr[:,k],Cte[:,k]
    ncls=int(ttr.max())+1
    T=np.zeros((ntr,ncls)); T[np.arange(ntr),ttr]=1
    Wp=np.linalg.lstsq(Htr,T,rcond=None)[0]
    pa=(Hte@Wp).argmax(1)==tte
    chance=max(np.bincount(tte))/len(tte)
    res['probes'][names[k]]={'probe_acc':round(float(pa.mean()),4),'chance':round(float(chance),4)}
json.dump(res,open('c4_results.json','w'))
print(json.dumps(res,indent=1))
