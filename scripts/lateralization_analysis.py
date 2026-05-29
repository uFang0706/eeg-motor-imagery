#!/usr/bin/env python3
"""Analyze Left vs Right lateralization using C4-C3 mu band power.
Direct replication of MATLAB-style analysis: FFT bandpass 8-13Hz, 
3.2-3.8s window, per-trial log power difference."""
import numpy as np
import scipy.io as sio
import re, os
from numpy.fft import fft, ifft, fftfreq

BASE = '/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched'

def bandpass(X, fs, lo, hi):
    X = np.array(X, dtype=np.float64)
    n = X.shape[-1]
    if X.ndim == 1:
        X = X.reshape(1, -1)
    Xc = X - X.mean(axis=1, keepdims=True)
    F = fft(Xc, axis=1)
    freqs = fftfreq(n, 1.0/fs)
    mask = (freqs >= lo) & (freqs <= hi)
    F[:, ~mask] = 0
    return np.real(ifft(F, axis=1))

def load_epoched(subj):
    sf = f'{BASE}/{subj}_epoched_8-30_auto90.set'
    EEG = sio.loadmat(sf, simplify_cells=True).get('EEG', sio.loadmat(sf, simplify_cells=True))
    fdt_path = f'{BASE}/{subj}_epoched_8-30_auto90.fdt'
    fdt_size = os.path.getsize(fdt_path)
    n_events = len(EEG.get('event', []))
    
    # Infer dimensions dynamically
    n_bytes = fdt_size // 4  # float32
    # Try standard 2500 timepoints first
    n_timepoints = 2500
    n_channels = n_bytes // (n_timepoints * n_events)
    if n_channels * n_timepoints * n_events * 4 != fdt_size:
        # Try to find correct dimensions
        for nt in [2500, 2400, 2300, 2200, 2100, 2000]:
            nc = n_bytes // (nt * n_events)
            if nc * nt * n_events * 4 == fdt_size and nc > 0:
                n_timepoints = nt; n_channels = nc; break
    
    data = np.frombuffer(open(fdt_path,'rb').read(), dtype=np.float32).reshape(
        (n_channels, n_timepoints, n_events), order='F')
    times = EEG['times'].flatten()
    srate = float(EEG.get('srate', 500))
    return data, times, srate, EEG.get('event', [])

def extract_lateralization(data, times, srate, events, t0_ms=3200, t1_ms=3800, 
                           lo=8, hi=13, C3=7, C4=24):
    idx0 = int((t0_ms - times[0]) / 1000 * srate)
    idx1 = int((t1_ms - times[0]) / 1000 * srate)
    L_vals, R_vals = [], []
    for tr in range(data.shape[2]):
        ev_type = str(events[tr].get('type',''))
        m = re.match(r'T(\d+)_task', ev_type)
        if not m: continue
        code = int(m.group(1))
        hand = 'L' if code <= 6 else 'R'
        window = data[[C3,C4], idx0:idx1, tr]  # (2, n_samples)
        mu = bandpass(window, srate, lo, hi)   # (2, n_samples)
        diff = np.log(np.mean(mu[1,:]**2)+1e-10) - np.log(np.mean(mu[0,:]**2)+1e-10)
        if hand == 'L': L_vals.append(diff)
        else: R_vals.append(diff)
    return np.array(L_vals), np.array(R_vals)

def loo_bacc_1d(X, y):
    """y is array of 'L'/'R' strings"""
    n = len(y)
    correct = 0
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Xtr = X[mask]; ytr = y[mask]
        L_mask = np.array([yy == 'L' for yy in ytr])
        R_mask = ~L_mask
        mL = Xtr[L_mask].mean(); mR = Xtr[R_mask].mean()
        thresh = (mL + mR) / 2
        pred = 'L' if X[i] > thresh else 'R'
        if pred == y[i]: correct += 1
    return correct / n

# All available subjects
subjects = ['sub001','sub002','sub003','sub004','sub005','sub007','sub008',
            'sub011','sub012','sub013','sub015','sub06','sub08']

print("=" * 60)
print("LEFT vs RIGHT: C4-C3 mu band (8-13 Hz), 3.2-3.8s")
print("=" * 60)

all_L, all_R = {}, {}
for subj in subjects:
    try:
        data, times, srate, events = load_epoched(subj)
        L_vals, R_vals = extract_lateralization(data, times, srate, events)
        all_L[subj] = L_vals; all_R[subj] = R_vals
        print(f"  {subj}: L={len(L_vals)}, R={len(R_vals)}, "
              f"L_mean={L_vals.mean():+.3f}, R_mean={R_vals.mean():+.3f}, "
              f"diff={L_vals.mean()-R_vals.mean():.3f}")
    except Exception as e:
        print(f"  {subj}: ERROR - {e}")

# Group LOO
L_list = [all_L[s] for s in subjects if s in all_L]
R_list = [all_R[s] for s in subjects if s in all_R]
all_L_arr = np.concatenate(L_list)
all_R_arr = np.concatenate(R_list)
y_all = np.array(['L']*len(all_L_arr) + ['R']*len(all_R_arr), dtype=object)
X_all = np.concatenate([all_L_arr, all_R_arr])
print(f"Total: L={len(all_L_arr)}, R={len(all_R_arr)}, y_all={len(y_all)}, X_all={len(X_all)}")
bacc_group = loo_bacc_1d(X_all, y_all)
print(f"\nGroup LOO bACC: {bacc_group:.4f} (n={len(y_all)})")

# Per-subject LOO
print("\nPer-subject LOO:")
for subj in subjects:
    if subj not in all_L: continue
    L = all_L[subj]; R = all_R[subj]
    y = np.array(['L']*len(L) + ['R']*len(R))
    X = np.concatenate([L, R])
    bacc = loo_bacc_1d(X, y)
    print(f"  {subj}: bACC={bacc:.4f}")

# Try different windows
print("\n" + "=" * 60)
print("Time window sweep (sub001)")
print("=" * 60)
data, times, srate, events = load_epoched('sub001')
for t0_ms in [500, 1000, 1500, 2000, 2500, 3000, 3200, 3500, 3800]:
    t1_ms = t0_ms + 600
    if t1_ms > 4000: continue
    L_vals, R_vals = extract_lateralization(data, times, srate, events, t0_ms, t1_ms)
    y = np.array(['L']*len(L_vals) + ['R']*len(R_vals))
    X = np.concatenate([L_vals, R_vals])
    bacc = loo_bacc_1d(X, y)
    lmean = L_vals.mean(); rmean = R_vals.mean()
    print(f"  {t0_ms}-{t1_ms}ms: L={lmean:+.3f}, R={rmean:+.3f}, bACC={bacc:.4f}")