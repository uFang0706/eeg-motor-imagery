#!/usr/bin/env python3
"""Left vs Right lateralization — fixed CSP, 50 permutations per window."""
import numpy as np, scipy.io as sio, os, json
from glob import glob
from scipy.linalg import solve, eig

print("Starting (fixed)...", flush=True)

BASE    = '/Users/yuwan/code/eeg/derivatives/eeglab'
EPO_DIR = os.path.join(BASE, '05_epoched')
OUT_DIR = os.path.join(BASE, 'logs/windowed_fbcsp_auto90/lateralization_time')
os.makedirs(OUT_DIR, exist_ok=True)

FS=500; M=4; LABELS=("Left","Right"); N_PERM=50
COND_MAP={"Left":["T01","T02","T03","T04","T05","T06"],"Right":["T07","T08","T09","T10","T11","T12"]}
WINDOWS=[(0.,.5),(.5,1.),(1.,1.5),(1.5,2.),(2.,2.5),(2.5,3.),
         (0.,1.),(1.,2.),(2.,3.),(0.,1.5),(1.5,3.),(0.,2.),(0.,3.)]

def bandpass_fft(X, fs, lo, hi):
    n=X.shape[-1]; freqs=np.fft.rfftfreq(n,1./fs)
    mask=(freqs>=lo)&(freqs<=hi); Xf=np.fft.rfft(X,axis=-1)
    Xf_f=np.zeros_like(Xf); Xf_f[...,mask]=Xf[...,mask]
    return np.fft.irfft(Xf_f,n=n,axis=-1).astype(np.float64)

def csp_feat(X, y, m):
    Xs=[X[np.array([l==c for l in y])] for c in LABELS]
    C=[np.mean([np.cov(t) for t in Xc],axis=0) for Xc in Xs]
    sumC=C[0]+C[1]+1e-6*np.eye(C[0].shape[0])
    R=solve(sumC,C[0]); D,V=eig(R); idx=np.argsort(D.real)
    W=np.hstack([V[:,idx[:m]],V[:,idx[-m:]]])
    Xp=np.einsum("nct,ck->nkt",X,W)
    return np.log(np.var(Xp,axis=-1)+1e-12), W

def centroid_pred(Xt, yt, Xe):
    cents={c:Xt[yt==c].mean(axis=0) for c in LABELS}
    dists=np.array([[np.sum((x-cents[c])**2) for c in LABELS] for x in Xe])
    return np.array(LABELS)[np.argmin(dists,axis=1)]

def bacc(yt, yp):
    tp=((yp==LABELS[0])&(yt==LABELS[0])).sum()
    tn=((yp==LABELS[1])&(yt==LABELS[1])).sum()
    fp=((yp==LABELS[1])&(yt==LABELS[0])).sum()
    fn=((yp==LABELS[0])&(yt==LABELS[1])).sum()
    return .5*(tp/(tp+fn+1e-12)+tn/(tn+fp+1e-12))

def loso_raw(X, yb, sub, m):
    subs=np.unique(sub); baccs=[]
    for s in subs:
        tm=(sub==s); trm=~tm; ytr=yb[trm]; yte=yb[tm]
        if len(np.unique(ytr))<2 or len(np.unique(yte))<2: continue
        lvtr,_=csp_feat(X[trm],ytr,m); lvte,_=csp_feat(X[tm],yte,m)
        lvte=(lvte-lvtr.mean(0))/(lvtr.std(0)+1e-12)
        baccs.append(bacc(yte,centroid_pred(lvtr,ytr,lvte)))
    return np.mean(baccs) if baccs else np.nan

def perm_raw(X, yb, sub, m, n=50):
    subs=np.unique(sub); null=[]
    for p in range(n):
        ys=yb.copy()
        for s in subs: idx=np.where(sub==s)[0]; np.random.shuffle(idx); ys[sub==s]=yb[idx]
        null.append(loso_raw(X,ys,sub,m))
        if (p+1)%25==0: print(f"    perm {p+1}/{n}", flush=True)
    return np.array(null)

# Load data
sets=sorted(glob(os.path.join(EPO_DIR,'*_8-30_auto90.set')))
all_X, all_y, all_sub = [], [], []
for sf in sets:
    subj=os.path.basename(sf).split('_')[0]
    mat=sio.loadmat(sf,simplify_cells=True); eeg=mat
    fdt=os.path.join(os.path.dirname(sf),eeg['data'])
    data=np.fromfile(fdt,dtype=np.float32).reshape((eeg['nbchan'],eeg['pnts'],eeg['trials']),order='F').transpose((2,0,1))
    labs=[]
    for ev in eeg['event']:
        code=str(ev['type']).replace('_task','')
        for l,cds in COND_MAP.items():
            if code in cds: labs.append(l); break
        else: labs.append('OTHER')
    if len(labs)<data.shape[0]: labs.extend(['OTHER']*(data.shape[0]-len(labs)))
    labs=labs[:data.shape[0]]
    msk=np.array([l in LABELS for l in labs])
    all_X.append(data[msk]); all_y.extend([l for l,m in zip(labs,msk) if m]); all_sub.extend([subj]*msk.sum())
    print(f"  {subj}: {msk.sum()} trials", flush=True)

X_all=np.concatenate(all_X,axis=0); y_all=np.array(all_y); sub_all=np.array(all_sub)
X_filt=bandpass_fft(X_all,FS,8,30)
print(f"Total: {len(y_all)} trials  Left:{(y_all=='Left').sum()}  Right:{(y_all=='Right').sum()}", flush=True)

# Run
res={}
for (t0,t1) in WINDOWS:
    t0i,t1i=int(t0*FS),int(t1*FS)
    Xw=X_filt[:,:,t0i:t1i]
    print(f"\n[{t0:.1f}-{t1:.1f}s]...", flush=True)
    b=loso_raw(Xw,y_all,sub_all,M)
    print(f"  real bACC={b:.4f}", flush=True)
    n=perm_raw(Xw,y_all,sub_all,M,N_PERM)
    p=float(np.mean(n>=b)); z=float((b-n.mean())/(n.std()+1e-12))
    print(f"  null={n.mean():.4f}±{n.std():.4f}  p={p:.4f}  z={z:.2f}  [{n.min():.4f},{n.max():.4f}]", flush=True)
    res[f"{t0:.1f}-{t1:.1f}s"]={"t0":t0,"t1":t1,"bACC":float(b),"null_mean":float(n.mean()),"null_std":float(n.std()),"p":p,"z":z,"n":t1i-t0i}

with open(os.path.join(OUT_DIR,"lateralization_time_windows.json"),"w") as f: json.dump(res,f,indent=2)
print("\n"+"="*60)
print("LATERALIZATION TIME COURSE")
print("="*60)
for w,d in sorted(res.items(),key=lambda x:(x[1]['t0'],x[1]['t1'])):
    s="***" if d['p']<.001 else "**" if d['p']<.01 else "*" if d['p']<.05 else "n.s."
    print(f"  {w:>10}  bACC={d['bACC']:.4f}  null={d['null_mean']:.4f}±{d['null_std']:.4f}  p={d['p']:.4f}  z={d['z']:+.2f}  {s}")
print("="*60)
