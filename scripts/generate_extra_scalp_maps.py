#!/usr/bin/env python3
"""
生成额外的 EEGLAB 风格 2D 头皮地形图：
1. 时间窗口序列头皮图（0-3s 内多个时间窗口的 mu ERD）
2. 差异头皮图（VMI vs MI，分频段）
3. C3/C4 对侧化头皮图（增强对侧化证据）
"""
import os, sys, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import scipy.io as sio
from scipy.signal import butter, filtfilt

FIG = '/Users/yuwan/code/eeg/figures'
DATA_DIR = '/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched'
os.makedirs(FIG, exist_ok=True)

def erd_cmap():
    return LinearSegmentedColormap.from_list('erd',
        ['#003366','#0055aa','#0077bb','#2299cc','#66ccee',
         '#aaddf5','#ffffff','#f5ddaa','#eeaa55','#cc7722','#993300'], N=256)

def RdBu_cmap():
    return LinearSegmentedColormap.from_list('RdBu_r',
        ['#003366','#0055aa','#2299cc','#66ccee','#ffffff',
         '#f5ddaa','#eeaa55','#cc7722','#993300'], N=256)

def mu_erd_blue_cmap():
    """Sequential blue map for negative-only Mu ERD values.
    Darker blue = stronger ERD (more negative); pale blue = weaker ERD.
    """
    return LinearSegmentedColormap.from_list('MuERD_Blue',
        ['#00224e', '#005b96', '#3aa3d8', '#b7e3f4', '#f4fbff'], N=256)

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
CHAN_LABELS = ['Fp1','Fz','F3','F7','FT9','FC5','FC1','C3','T7','TP9','CP5','CP1',
               'Pz','P3','P7','O1','Oz','O2','P4','P8','TP10','CP6','CP2','Cz',
               'C4','T8','FT10','FC6','FC2','F4','F8','Fp2']
XY = np.array([ELECTRODES_2D[k] for k in CHAN_LABELS])
NX, NY = XY[:,0], XY[:,1]

TASK_CODE = {
    'T01':('L','MI'),'T02':('L','MI'),'T03':('L','VMI'),'T04':('L','VMI'),
    'T05':('L','REAL'),'T06':('L','REAL'),'T07':('R','MI'),'T08':('R','MI'),
    'T09':('R','VMI'),'T10':('R','VMI'),'T11':('R','REAL'),'T12':('R','REAL')
}

def load_set(path):
    mat = sio.loadmat(path)
    fdt_path = path.replace('.set', '.fdt')
    nbchan = int(mat['nbchan'][0,0]); trials = int(mat['trials'][0,0])
    pnts = int(mat['pnts'][0,0]); srate = float(mat['srate'][0,0])
    times = mat['times'].flatten()
    # EEGLAB stores times in milliseconds; plotting code uses seconds.
    # If we see a range like -1000..4000, convert to -1..4 seconds.
    if np.nanmax(np.abs(times)) > 10:
        times = times / 1000.0
    raw = np.fromfile(fdt_path, dtype=np.float32)
    data = raw.reshape((trials, nbchan, pnts))
    data = np.transpose(data, (0, 2, 1))
    epochs = mat['epoch']
    evtypes = []
    for i in range(trials):
        ev_raw = epochs[0,i]['eventtype']
        if isinstance(ev_raw, np.ndarray) and ev_raw.dtype != object:
            ev = str(ev_raw[0]) if ev_raw.size > 0 else 'unknown'
        elif isinstance(ev_raw, (list, np.ndarray)):
            ev = str(ev_raw[0]) if len(ev_raw) > 0 else 'unknown'
        else:
            ev = str(ev_raw)
        evtypes.append(ev.replace('_task',''))
    return data, np.array(evtypes), times, srate

def butter_bandpass(low, high, fs, order=4):
    b, a = butter(order, [low/(fs/2), high/(fs/2)], btype='band')
    return b, a

def erd_pct(data, times, srate, band, t_win=(0.5,3.5), t_bl=(-1,0)):
    """Compute ERD% for data in shape (n_trials, n_times, n_chs)."""
    b, a = butter_bandpass(band[0], band[1], srate)
    n_trials, n_pnts, n_chans = data.shape
    filtered = np.zeros_like(data)
    for t in range(n_trials):
        for ch in range(n_chans):
            filtered[t,:,ch] = filtfilt(b, a, data[t,:,ch])
    pow_sig = filtered ** 2
    b_mask = (times >= t_bl[0]) & (times <= t_bl[1])
    w_mask = (times >= t_win[0]) & (times <= t_win[1])
    if b_mask.sum() == 0 or w_mask.sum() == 0:
        return np.zeros(n_chans)
    pow_bl = pow_sig[:, b_mask, :].mean(axis=1, keepdims=True)
    pow_pct = ((pow_sig / (pow_bl + 1e-12)) - 1) * 100
    win_power = pow_pct[:, w_mask, :].mean(axis=1)
    return np.nan_to_num(win_power.mean(axis=0), nan=0.0, posinf=0.0, neginf=0.0)  # (n_chans,)

def draw_topo(ax, power, vmin, vmax, title='', cmap=None):
    from scipy.interpolate import Rbf
    from matplotlib.patches import Circle, Polygon, Arc
    cmap = cmap or erd_cmap()
    grid_n = 300
    gi = np.linspace(-1.08, 1.08, grid_n)
    gj = np.linspace(-1.08, 1.08, grid_n)
    X, Y = np.meshgrid(gi, gj)
    rbf = Rbf(NX, NY, power, function='multiquadric', smooth=0.10)
    Z = rbf(X, Y)
    outer_mask = X**2 + Y**2 > 0.95**2
    Z[outer_mask] = np.nan
    mask = X**2 + Y**2 > 1.02**2
    Zm = np.ma.array(Z, mask=mask)
    ax.contourf(X, Y, Zm, levels=np.linspace(vmin, vmax, 25),
                cmap=cmap, extend='both', antialiased=True)
    ax.add_patch(Circle((0,0), 1.0, fill=False, color='#444', lw=1.4, zorder=10))
    ax.add_patch(Polygon([[-0.07,0.99],[0,1.12],[0.07,0.99]], closed=False,
                         fill=False, color='#444', lw=1.2, zorder=11, joinstyle='round'))
    for ex, ey in [(-1.09,-0.08), (1.09,-0.08)]:
        ax.add_patch(Arc((ex,ey), 0.14, 0.14, theta1=30, theta2=150,
                         color='#444', lw=1.1, zorder=11))
    ax.scatter(NX, NY, s=7, c='white', edgecolors='#444', zorder=12, linewidths=0.35, alpha=0.75)
    ax.set_xlim(-1.18,1.18); ax.set_ylim(-1.14,1.22)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title, fontsize=8, pad=2)

# Load all subjects
files = sorted(glob.glob(f'{DATA_DIR}/*epoched_8-30_auto90.set'))
subjects_data = {}
for fpath in files:
    sub = os.path.basename(fpath).replace('_epoched_8-30_auto90.set', '')
    data, evtypes, times, srate = load_set(fpath)
    by_task = {}
    for e, ev in enumerate(evtypes):
        code = TASK_CODE.get(ev, (None,None))
        if code[0] is not None:
            key = f'{code[0]} {code[1]}'
            by_task.setdefault(key, []).append(data[e:e+1])
    for k in by_task:
        by_task[k] = np.concatenate(by_task[k], axis=0)
    subjects_data[sub] = (by_task, times, srate)

print(f'Loaded {len(subjects_data)} subjects')

# =============================================================================
# NEW FIG 1: Mu ERD time-window sequence (how ERD evolves over time)
# =============================================================================
print('\n生成新图1: Mu ERD 时间窗口序列 ...')
twindows = [(0.0,0.5),(0.5,1.0),(1.0,1.5),(1.5,2.0),(2.0,2.5),(2.5,3.0),(3.0,3.5),(3.5,4.0)]
conditions = ['L MI', 'R MI', 'L VMI', 'R VMI']

fig, axes = plt.subplots(len(twindows), len(conditions), figsize=(14, 16))
fig.suptitle('Mu Band (8–13 Hz) ERD Evolution Over Time — Grand Average (n=13)\n'
             'Baseline: −1–0 s | Sequential scale: darker blue = stronger ERD / suppression', fontsize=11, fontweight='bold', y=1.01)

for row, (t0, t1) in enumerate(twindows):
    for col, cond in enumerate(conditions):
        all_erd = []
        for sub, (by_task, times, srate) in subjects_data.items():
            if cond in by_task:
                erd = erd_pct(by_task[cond], times, srate, (8,13), t_win=(t0,t1))
                all_erd.append(erd)
        if all_erd:
            avg = np.mean(all_erd, axis=0)
        else:
            avg = np.zeros(32)
        ax = axes[row, col]
        # Mu values in these 8–30 Hz post-ICA epochs are negative-only and tightly
        # concentrated around -98..-80% for 0–3.5 s; the previous (-80, 20) range
        # clipped almost every panel into identical dark blue. Use a negative-only
        # sequential scale so spatial/temporal differences remain visible without
        # falsely implying positive ERS/warm colors.
        vrange = (-100, -60)
        draw_topo(ax, avg, vrange[0], vrange[1],
                  title=f'{cond}\n{t0:.1f}–{t1:.1f}s' if row == 0 else f'{t0:.1f}–{t1:.1f}s',
                  cmap=mu_erd_blue_cmap())
        if col == 0:
            ax.annotate(f'{t0:.1f}–{t1:.1f}s', xy=(0.02, 0.97), xycoords='axes fraction',
                       fontsize=7, va='top', color='#1f5878', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{FIG}/figA13_mu_erd_evolution.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('  ✓ figA13_mu_erd_evolution.png')

# =============================================================================
# NEW FIG 2: Beta band ERD time-window sequence
# =============================================================================
print('\n生成新图2: Beta ERD 时间窗口序列 ...')
fig, axes = plt.subplots(len(twindows), len(conditions), figsize=(14, 16))
fig.suptitle('Beta Band (13–30 Hz) ERD/ERS Evolution Over Time — Grand Average (n=13)\n'
             'Baseline: −1–0 s | Color: ERD% (negative = ERD, positive = ERS/enhancement)',
             fontsize=11, fontweight='bold', y=1.01)

for row, (t0, t1) in enumerate(twindows):
    for col, cond in enumerate(conditions):
        all_erd = []
        for sub, (by_task, times, srate) in subjects_data.items():
            if cond in by_task:
                erd = erd_pct(by_task[cond], times, srate, (13,30), t_win=(t0,t1))
                all_erd.append(erd)
        if all_erd:
            avg = np.mean(all_erd, axis=0)
        else:
            avg = np.zeros(32)
        ax = axes[row, col]
        vrange = (-80, 50)
        draw_topo(ax, avg, vrange[0], vrange[1],
                  title=f'{cond}\n{t0:.1f}–{t1:.1f}s' if row == 0 else f'{t0:.1f}–{t1:.1f}s',
                  cmap=erd_cmap())
        if col == 0:
            ax.annotate(f'{t0:.1f}–{t1:.1f}s', xy=(0.02, 0.97), xycoords='axes fraction',
                       fontsize=7, va='top', color='#1f5878', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{FIG}/figA14_beta_erd_evolution.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('  ✓ figA14_beta_erd_evolution.png')

# =============================================================================
# NEW FIG 3: C3 vs C4 lateralization index scalp map
# =============================================================================
print('\n生成新图3: 对侧化指数头皮图 ...')
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle('Motor Cortex Lateralization Index (C3 vs C4 ERD Asymmetry)\n'
             'Positive = Left hemisphere dominant (right-hand MI) | Grand avg n=13',
             fontsize=11, fontweight='bold', y=1.05)

c3_idx = CHAN_LABELS.index('C3')
c4_idx = CHAN_LABELS.index('C4')

conditions_pairs = [('L MI', 'R MI', 'Left vs Right Hand MI'), 
                    ('L VMI', 'R VMI', 'Left vs Right Hand VMI')]

all_lateralization = {}
for i, (cond1, cond2, name) in enumerate(conditions_pairs):
    # For each subject, compute C3-C4 for cond1 and C4-C3 for cond2
    lat_maps = []
    for sub, (by_task, times, srate) in subjects_data.items():
        if cond1 in by_task and cond2 in by_task:
            erd1 = erd_pct(by_task[cond1], times, srate, (8,13), t_win=(0.5,3.5))
            erd2 = erd_pct(by_task[cond2], times, srate, (8,13), t_win=(0.5,3.5))
            # Lateralization: (MI_left - MI_right) at each channel
            lat = erd1 - erd2  # positive = L MI has stronger ERD than R MI
            lat_maps.append(lat)
    if lat_maps:
        grand_lat = np.mean(lat_maps, axis=0)
        v_abs = max(abs(grand_lat.min()), abs(grand_lat.max()), 10)
        all_lateralization[name] = grand_lat
    else:
        grand_lat = np.zeros(32)
        v_abs = 10

    ax = axes[i]
    cmap = RdBu_cmap()
    draw_topo(ax, grand_lat, -v_abs, v_abs, title=name, cmap=cmap)
    ax.annotate('C3', xy=(NX[c3_idx], NY[c3_idx]), fontsize=7, ha='center', color='gray')
    ax.annotate('C4', xy=(NX[c4_idx], NY[c4_idx]), fontsize=7, ha='center', color='gray')

# Blank panels for layout
for i in range(2):
    ax = axes[2+i]
    ax.axis('off')

plt.tight_layout()
plt.savefig(f'{FIG}/figA15_lateralization_scalp.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('  ✓ figA15_lateralization_scalp.png')

print('\n✅ 额外 EEGLAB 头皮图生成完成！')
