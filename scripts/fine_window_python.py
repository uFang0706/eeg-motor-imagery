#!/usr/bin/env python3
"""Fine-grained time-window CSP analysis for MI_vs_VMI and VMI_vs_REAL.
Sliding window: 0.8s duration, 0.1s step.
"""
import numpy as np
import scipy.io as sio
import os, json, re
from glob import glob

BASE = '/Users/yuwan/code/eeg/derivatives/eeglab'
EPO_DIR = os.path.join(BASE, '05_epoched')
OUT_DIR = '/Users/yuwan/code/eeg/derivatives/eeglab/logs/windowed_fbcsp_auto90/fine_window'
os.makedirs(OUT_DIR, exist_ok=True)

WIN_DUR = 0.8
STEP = 0.1
FS = 500
M = 4
N_SHUFFLES = 200


def condition_factors(code):
    hand = 'L' if code <= 6 else 'R'
    pair = (code - 1) % 6 + 1
    if pair <= 2:
        mode = 'MI'
    elif pair <= 4:
        mode = 'VMI'
    else:
        mode = 'REAL'
    action = 'Open' if code % 2 == 1 else 'Close'
    return hand, mode, action


print("Loading auto90 epoched .set files...")
sets = sorted(glob(os.path.join(EPO_DIR, '*_8-30_auto90.set')))
all_X, all_y_mode, all_y_hand, all_sub = [], [], [], []

for sf in sets:
    mat = sio.loadmat(sf, simplify_cells=True)
    eeg = mat
    nbchan = eeg['nbchan']
    n_trials_file = eeg['trials']
    n_pts_file = eeg['pnts']

    fdt_path = os.path.join(os.path.dirname(sf), eeg['data'])
    data = np.fromfile(fdt_path, dtype=np.float32)
    data = data.reshape((nbchan, n_pts_file, n_trials_file), order='F')
    data = np.moveaxis(data, 0, 1)

    times_full = np.array(eeg['times']).flatten()

    # Full epoch: 0 to 3.998s
    times_full_rel = times_full / 1000.0

    # 0-1.5s window
    win_mask = (times_full_rel >= 0.0) & (times_full_rel <= 1.5)
    data_win = data[win_mask, :, :]
    times_win = times_full_rel[win_mask]

    for tr_idx, ev in enumerate(eeg['event']):
        ev_type = str(ev.get('type', ''))
        m = re.match(r'T(\d+)_task', ev_type)
        if not m:
            continue
        code = int(m.group(1))
        if code < 1 or code > 12:
            continue
        hand, mode, action = condition_factors(code)

        if tr_idx >= data_win.shape[2]:
            continue
        epoch = data_win[:, :, tr_idx]
        all_X.append(epoch)
        all_y_mode.append(mode)
        all_y_hand.append(hand)
        all_sub.append(os.path.basename(sf).split('_')[0])

X_raw = np.stack(all_X, axis=0).astype(np.float64)
y_mode = np.array(all_y_mode)
y_hand = np.array(all_y_hand)
sub_arr = np.array(all_sub)
N_TRIALS, N_PTS, N_CH = X_raw.shape
t_rel = times_win

print(f"  Total: {N_TRIALS} trials, {N_CH} ch, {N_PTS} pts ({t_rel[0]:.3f} to {t_rel[-1]:.3f}s)")
for c in ['MI', 'VMI', 'REAL']:
    print(f"    {c}: {np.sum(y_mode==c)}")
for c in ['L', 'R']:
    print(f"    {c} (hand): {np.sum(y_hand==c)}")


def csp_train(X, y, m):
    from scipy.linalg import eig as scipy_eig
    classes = np.unique(y)
    n_ch = X.shape[1]
    C1 = np.zeros((n_ch, n_ch))
    C2 = np.zeros((n_ch, n_ch))
    n1 = n2 = 0
    for i, label in enumerate(y):
        x = X[i] - X.mean(axis=0)
        if label == classes[0]:
            C1 += np.outer(x, x)
            n1 += 1
        else:
            C2 += np.outer(x, x)
            n2 += 1
    if n1 > 0: C1 /= n1
    if n2 > 0: C2 /= n2
    reg = 1e-6 * np.trace(C1 + C2) / n_ch * np.eye(n_ch)
    C1r = C1 + reg
    C2r = C2 + reg
    C_sum = C1r + C2r
    D_v, V_v = np.linalg.eigh(C_sum)
    idx = np.argsort(D_v)[::-1]
    V_v = V_v[:, idx]
    n_pca = min(m * 2, n_ch)
    P = V_v[:, :n_pca]
    Cp1 = P.T @ C1r @ P
    Cp2 = P.T @ C2r @ P
    Cp_sum = Cp1 + Cp2 + 1e-8 * np.eye(n_pca)
    D_csp, V_csp = scipy_eig(Cp1, Cp_sum)
    D_csp = np.real(D_csp)
    idx_csp = np.argsort(D_csp)
    W_pca = V_csp[:, np.concatenate([idx_csp[:m], idx_csp[-m:]])]
    W = P @ W_pca
    return W


def csp_features_from_avg(X_avg, W):
    Xc = X_avg - X_avg.mean(axis=0)
    Z = Xc @ W
    v = Z ** 2
    denom = v.sum(axis=1, keepdims=True) + 1e-10
    return np.log(v / denom + 1e-10)


def loso_bacc(X, y, sub, m):
    X_avg = X.mean(axis=1)
    subs = np.unique(sub)
    fold_bacc = []
    for te_sub in subs:
        tr_mask = sub != te_sub
        te_mask = sub == te_sub
        X_tr, y_tr = X_avg[tr_mask], y[tr_mask]
        X_te, y_te = X_avg[te_mask], y[te_mask]
        if len(np.unique(y_tr)) < 2:
            continue
        W = csp_train(X_tr, y_tr, m)
        f_tr = csp_features_from_avg(X_tr, W)
        f_te = csp_features_from_avg(X_te, W)
        classes = np.unique(y_tr)
        c1 = f_tr[y_tr == classes[0]].mean(axis=0)
        c2 = f_tr[y_tr == classes[1]].mean(axis=0)
        d1 = np.sum((f_te - c1) ** 2, axis=1)
        d2 = np.sum((f_te - c2) ** 2, axis=1)
        y_pred = np.where(d1 < d2, classes[0], classes[1])
        fold_bacc.append(np.mean(y_pred == y_te))
    return np.mean(fold_bacc) if fold_bacc else np.nan


print(f"\nSliding window (win={WIN_DUR}s, step={STEP}s, m={M})")

windows = []
t_cur = t_rel[0]
while t_cur + WIN_DUR <= t_rel[-1] + 1e-9:
    t0_s = t_cur
    t1_s = t_cur + WIN_DUR
    idx0 = max(0, int(round((t0_s - t_rel[0]) * FS)))
    idx1 = min(N_PTS, idx0 + int(WIN_DUR * FS))
    windows.append((t0_s, t1_s, slice(idx0, idx1)))
    t_cur += STEP

print(f"  {len(windows)} windows:")
for w in windows[:3]:
    print(f"    {w[0]:.1f}-{w[1]:.1f}s")
if len(windows) > 3:
    print(f"    ...")

tasks = [
    ('MI_vs_VMI', ['MI', 'VMI'], 'y_mode'),
    ('VMI_vs_REAL', ['VMI', 'REAL'], 'y_mode'),
    ('Left_vs_Right', ['L', 'R'], 'y_hand'),
]
results = {}

for task_name, task_labels, y_src in tasks:
    print(f"\n=== {task_name} ===")
    y_arr = y_mode if y_src == 'y_mode' else y_hand
    mask = np.isin(y_arr, task_labels)
    X_task = X_raw[mask]
    y_task = y_arr[mask]
    sub_task = sub_arr[mask]

    bacces = []
    for wi, (t0_s, t1_s, sl) in enumerate(windows):
        X_win = X_task[:, sl, :]
        bacc = loso_bacc(X_win, y_task, sub_task, M)
        bacces.append(bacc)
        status = "✓" if bacc > 0.55 else ("~" if bacc > 0.50 else " ")
        if wi < 5 or wi >= len(windows) - 2:
            print(f"  [{wi+1}/{len(windows)}] {t0_s:.1f}-{t1_s:.1f}s: bACC={bacc:.4f} {status}")

    mid_ts = [t0_s + WIN_DUR / 2 for t0_s, t1_s, _ in windows]
    results[task_name] = {'mid_ts': mid_ts, 'bacces': bacces,
                          'windows': [(t0, t1) for t0, t1, _ in windows]}

    best_idx = np.nanargmax(bacces)
    best_t0, best_t1 = windows[best_idx][0], windows[best_idx][1]
    best_bacc = bacces[best_idx]
    print(f"  Best: {best_t0:.1f}-{best_t1:.1f}s, bACC={best_bacc:.4f}")

    print(f"  Running permutation test (n=200)...")
    X_best = X_task[:, windows[best_idx][2], :]
    null_bacces = []
    for s_i in range(N_SHUFFLES):
        y_shuff = y_task[np.random.permutation(len(y_task))]
        nb = loso_bacc(X_best, y_shuff, sub_task, M)
        if not np.isnan(nb):
            null_bacces.append(nb)
    null_bacces = np.array(null_bacces)
    p_val = float(np.mean(null_bacces >= best_bacc))
    z_score = float((best_bacc - null_bacces.mean()) / (null_bacces.std() + 1e-10))
    print(f"  Permutation: observed={best_bacc:.4f}, null_mean={null_bacces.mean():.4f}, p={p_val:.4f}, z={z_score:.2f}")
    results[task_name]['perm_best'] = {
        't0': best_t0, 't1': best_t1, 'bacc': float(best_bacc),
        'p': p_val, 'z': z_score, 'null_mean': float(null_bacces.mean()),
        'null_std': float(null_bacces.std())}

with open(os.path.join(OUT_DIR, 'fine_window_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {OUT_DIR}/fine_window_results.json")

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'MI_vs_VMI': '#1976D2', 'VMI_vs_REAL': '#D32F2F', 'Left_vs_Right': '#388E3C'}
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ai, (task_name, res) in enumerate(results.items()):
        ax = axes[ai]
        bacces = np.array(res['bacces'])
        mid_ts = np.array(res['mid_ts'])
        col = colors.get(task_name, '#555')
        ax.fill_between(mid_ts, 0.5, bacces, where=(bacces > 0.5), alpha=0.2, color=col)
        ax.plot(mid_ts, bacces, '-o', color=col, linewidth=1.8, markersize=5)
        ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        for thr in [0.55, 0.60]:
            ax.axhline(thr, color='gray', linestyle=':', alpha=0.25, linewidth=0.8)
        pb = res.get('perm_best', {})
        if pb:
            ax.axvspan(pb['t0'], pb['t1'], alpha=0.12, color=col)
            ax.set_title(f"{task_name} | Best: {pb['t0']:.1f}-{pb['t1']:.1f}s  "
                         f"bACC={pb['bacc']:.3f}  p={pb['p']:.4f}  z={pb['z']:.2f}", fontsize=9)
        ax.set_ylabel('bACC', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0.42, 0.70])
    axes[-1].set_xlabel('Window center (s)', fontsize=9)
    if len(mid_ts) > 0:
        axes[-1].set_xlim([mid_ts[0] - 0.05, mid_ts[-1] + 0.05])
    fig.suptitle(f'Fine-Grained Time Course  |  win={WIN_DUR}s  step={STEP}s  m={M}', fontsize=11, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(os.path.join(OUT_DIR, 'timecourse_all_tasks.png'), dpi=150)
    plt.close()
    print(f"Saved timecourse_all_tasks.png")

    for task_name, res in results.items():
        fig, ax = plt.subplots(figsize=(10, 3.5))
        bacces = np.array(res['bacces'])
        mid_ts = np.array(res['mid_ts'])
        col = colors.get(task_name, '#555')
        ax.fill_between(mid_ts, 0.5, bacces, where=(bacces > 0.5), alpha=0.25, color=col)
        ax.plot(mid_ts, bacces, '-o', color=col, linewidth=2, markersize=5)
        ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
        pb = res.get('perm_best', {})
        if pb:
            ax.axvspan(pb['t0'], pb['t1'], alpha=0.12, color=col)
            ax.set_title(f"{task_name} | Best {pb['t0']:.1f}-{pb['t1']:.1f}s  "
                         f"bACC={pb['bacc']:.3f}  p={pb['p']:.4f}  z={pb['z']:.2f}", fontsize=10)
        ax.set_xlabel('Window center (s)')
        ax.set_ylabel('bACC')
        ax.set_ylim([0.42, 0.70])
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f'timecourse_{task_name}.png'), dpi=150)
        plt.close()
        print(f"Saved timecourse_{task_name}.png")

except Exception as e:
    print(f"Plotting failed: {e}")
    import traceback; traceback.print_exc()

print("\nDone!")
