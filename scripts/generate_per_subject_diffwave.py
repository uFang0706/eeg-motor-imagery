#!/usr/bin/env python3
"""
Generate per-subject KMI-VMI difference wave 2D scalp topomaps (A.8).
Uses MNE to load .set files, RMS band power method.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.signal import butter, filtfilt
from scipy.interpolate import Rbf
import mne, os, warnings
warnings.filterwarnings('ignore')

# Font
_FONT_PATH = '/System/Library/Fonts/STHeiti Medium.ttc'
if os.path.exists(_FONT_PATH):
    fm.fontManager.addfont(_FONT_PATH)
    _heiti_prop = fm.FontProperties(fname=_FONT_PATH)
else:
    _heiti_prop = None

# Standard 10–20 2D coordinates, shared with all other scalp maps
CHAN_LABELS = ['Fp1','Fz','F3','F7','FT9','FC5','FC1','C3','T7','TP9','CP5','CP1',
               'Pz','P3','P7','O1','Oz','O2','P4','P8','TP10','CP6','CP2','Cz',
               'C4','T8','FT10','FC6','FC2','F4','F8','Fp2']
ELECTRODES_2D = {
    'Fp1':(-0.330,0.941), 'Fz':(0.004,0.661), 'F3':(-0.595,0.629), 'F7':(-0.848,0.512),
    'FT9':(-0.848,0.147), 'FC5':(-0.929,0.224), 'FC1':(-0.375,0.287),
    'C3':(-0.707,-0.126), 'T7':(-0.977,-0.186), 'TP9':(-0.796,-0.432),
    'CP5':(-0.818,-0.479), 'CP1':(-0.326,-0.435), 'Pz':(0.003,-0.701),
    'P3':(-0.481,-0.715), 'P7':(-0.702,-0.712), 'O1':(-0.252,-0.965),
    'Oz':(0.001,-0.992), 'O2':(0.256,-0.964), 'P4':(0.499,-0.704), 'P8':(0.707,-0.707),
    'TP10':(0.795,-0.434), 'CP6':(0.831,-0.460), 'CP2':(0.352,-0.431),
    'Cz':(0.004,-0.091), 'C4':(0.721,-0.117), 'T8':(0.979,-0.173),
    'FT10':(0.848,0.145), 'FC6':(0.930,0.233), 'FC2':(0.386,0.293),
    'F4':(0.607,0.636), 'F8':(0.846,0.515), 'Fp2':(0.331,0.940)
}
XY = np.array([ELECTRODES_2D[ch] for ch in CHAN_LABELS])
CHAN_X, CHAN_Y = XY[:, 0], XY[:, 1]

def butter_bandpass(low, high, fs, order=4):
    nyq = fs / 2.0
    b, a = butter(order, [max(low/nyq,0.001), min(high/nyq,0.999)], btype='band')
    return b, a

def compute_mu_power(data, times, srate, t_start_ms=2000, t_end_ms=3000, baseline_ms=(-1000,0)):
    """
    Compute mu band (8-13 Hz) power as % change from baseline (RMS method).
    data: (n_epochs, n_channels, n_times) — MNE layout
    Returns: (n_channels,) array of % changes
    """
    # MNE: (epochs, channels, times); we want (epochs, times, channels) for filtering
    data = np.moveaxis(data, 1, 2)  # → (n_epochs, n_times, n_channels)
    b, a = butter_bandpass(8, 13, srate)
    n_trials, n_pnts, n_chans = data.shape
    filt_all = np.zeros_like(data)
    for i in range(n_trials):
        for ch in range(n_chans):
            filt_all[i, :, ch] = filtfilt(b, a, data[i, :, ch])
    pow_all = filt_all ** 2  # (n_trials, n_pnts, n_chans)

    bl_s = np.argmin(np.abs(times - baseline_ms[0]))
    bl_e = np.argmin(np.abs(times - baseline_ms[1]))
    bl_pow = pow_all[:, bl_s:bl_e+1, :].mean(axis=1)   # (n_trials, n_chans)
    w_s  = np.argmin(np.abs(times - t_start_ms/1000))
    w_e  = np.argmin(np.abs(times - t_end_ms/1000))
    win_pow = pow_all[:, w_s:w_e+1, :].mean(axis=1)    # (n_trials, n_chans)

    pct = ((win_pow - bl_pow) / (bl_pow + 1e-12)) * 100  # (n_trials, n_chans)
    return pct.mean(axis=0)  # (n_chans,) = mean across trials

def draw_topomap(ax, values, cmap='RdBu_r', vmin=-20, vmax=20,
                 title=None, show_ch_labels=False):
    grid_n = 400
    gi = np.linspace(-1.08, 1.08, grid_n)
    gj = np.linspace(-1.08, 1.08, grid_n)
    XI, YI = np.meshgrid(gi, gj)
    rbf = Rbf(CHAN_X, CHAN_Y, values, function='multiquadric', smooth=0.10)
    ZI = rbf(XI, YI)
    ZI = np.clip(ZI, vmin, vmax)
    mask = (XI**2 + YI**2) > 1.0
    ZI = np.ma.array(ZI, mask=mask)
    ax.imshow(ZI, cmap=cmap, extent=[-1.08, 1.08, -1.08, 1.08],
              origin='lower', vmin=vmin, vmax=vmax, alpha=0.9, interpolation='bicubic')
    # Draw standard head outline with nose/ears
    from matplotlib.patches import Circle, Polygon, Arc
    ax.add_patch(Circle((0,0), 1.0, fill=False, lw=1.4, ec='black', zorder=10))
    ax.add_patch(Polygon([[-0.07,0.99],[0,1.12],[0.07,0.99]], closed=False,
                         fill=False, lw=1.2, ec='black', joinstyle='round', zorder=11))
    for ex, ey in [(-1.09,-0.08),(1.09,-0.08)]:
        ax.add_patch(Arc((ex,ey), 0.14, 0.14, theta1=30, theta2=150,
                         lw=1.1, ec='black', zorder=11))
    # Draw electrode points unobtrusively
    ax.scatter(CHAN_X, CHAN_Y, c='white', edgecolors='black', s=7, linewidths=0.35, zorder=12, alpha=0.75)
    if show_ch_labels:
        for i, ch in enumerate(CHAN_LABELS):
            ax.text(CHAN_X[i], CHAN_Y[i], ch, fontsize=5, ha='center', va='bottom')
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=8, fontweight='bold')

# Data
DATA_DIR = '/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched'
OUT_DIR = '/Users/yuwan/code/eeg/figures'
TASK_MAP = {
    'T01_task':('MI','L'),  'T02_task':('MI','L'),  'T03_task':('VMI','L'),
    'T04_task':('VMI','L'), 'T05_task':('REAL','L'),'T06_task':('REAL','L'),
    'T07_task':('MI','R'),  'T08_task':('MI','R'),  'T09_task':('VMI','R'),
    'T10_task':('VMI','R'), 'T11_task':('REAL','R'),'T12_task':('REAL','R'),
}
SUBJECTS = ['sub001','sub002','sub003','sub004','sub005','sub007','sub008',
            'sub011','sub012','sub013','sub015','sub06','sub08']

n = len(SUBJECTS)
N_COLS = 4
N_ROWS = 4
fig = plt.figure(figsize=(20, 16))
title_text = ('MI vs VMI 差异波头皮地形图\\n'
              'Mu频段(8-13Hz) | 分析窗口2-3秒 | 暖色=MI时mu抑制更强 | 冷色=VMI时mu抑制更强')
if _heiti_prop:
    fig.suptitle(title_text, fontproperties=_heiti_prop, fontsize=13, fontweight='bold', y=0.98)
else:
    fig.suptitle(title_text, fontsize=13, fontweight='bold', y=0.98)

success = 0
for idx, subj in enumerate(SUBJECTS):
    set_file = f'{DATA_DIR}/{subj}_epoched_8-30_auto90.set'
    ax = fig.add_subplot(N_ROWS, N_COLS, idx + 1)
    if not os.path.exists(set_file):
        ax.text(0.5, 0.5, f'{subj}\\n无数据', ha='center', va='center',
                fontsize=9, transform=ax.transAxes, color='gray')
        ax.set_title(subj, fontsize=9, fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])
        continue
    try:
        ep = mne.io.read_epochs_eeglab(set_file, verbose=False)
        ep.set_montage('standard_1020')
        def get(task):
            ids = [k for k,v in TASK_MAP.items() if v == task]
            return ep[ids].copy() if ids else None
        mi_parts  = [ep for ep in [get(('MI','L')),  get(('MI','R'))]  if ep is not None]
        vmi_parts = [ep for ep in [get(('VMI','L')), get(('VMI','R'))] if ep is not None]
        mi_ep  = mne.concatenate_epochs(mi_parts)  if mi_parts  else None
        vmi_ep = mne.concatenate_epochs(vmi_parts) if vmi_parts else None
        if mi_ep is None or vmi_ep is None or len(mi_ep) < 2 or len(vmi_ep) < 2:
            ax.text(0.5, 0.5, f'{subj}\\n试次不足', ha='center', va='center',
                    fontsize=9, transform=ax.transAxes, color='orange')
            ax.set_title(subj, fontsize=9, fontweight='bold')
            ax.set_xticks([]); ax.set_yticks([])
            continue
        data_mi  = mi_ep.get_data()   # (n, pnts, ch)
        data_vmi = vmi_ep.get_data()
        times    = mi_ep.times
        sf       = mi_ep.info['sfreq']
        mi_pow  = compute_mu_power(data_mi,  times, sf)
        vmi_pow = compute_mu_power(data_vmi, times, sf)
        diff     = mi_pow - vmi_pow
        draw_topomap(ax, diff, cmap='RdBu_r', vmin=-20, vmax=20,
                     title=f'{subj}  (MI={len(mi_ep)}, VMI={len(vmi_ep)})',
                     show_ch_labels=False)
        success += 1
    except Exception as e:
        ax.text(0.5, 0.5, f'{subj}\\nError: {str(e)[:40]}', ha='center', va='center',
                fontsize=7, transform=ax.transAxes, color='red')
        ax.set_title(subj, fontsize=9, fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])

# Colorbar
cbar_ax = fig.add_axes([0.91, 0.15, 0.012, 0.3])
sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(-20, 20))
sm.set_array([])
fig.colorbar(sm, cax=cbar_ax, label='%变化 (MI − VMI)')

plt.subplots_adjust(left=0.03, right=0.89, top=0.92, bottom=0.04,
                    wspace=0.30, hspace=0.50)
out_path = f'{OUT_DIR}/figA8_per_subject_diffwave_topomaps.png'
plt.savefig(out_path, dpi=130, bbox_inches='tight', facecolor='white')
plt.close()
print(f"✅ Saved: {out_path}  ({success}/{n} subjects)")
