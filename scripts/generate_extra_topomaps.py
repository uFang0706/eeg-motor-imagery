#!/usr/bin/env python3
"""
生成补充 EEGLAB 风格头皮地形图
"""
import os, sys, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import mne
from mne.filter import filter_data
from scipy.signal import butter, filtfilt

FIG = '/Users/yuwan/code/eeg/figures'
DATA_DIR = '/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched'
os.makedirs(FIG, exist_ok=True)

# EEGLAB 风格配色
def erd_cmap():
    return LinearSegmentedColormap.from_list('erd',
        ['#003366','#0055aa','#0077bb','#2299cc','#66ccee',
         '#aaddf5','#ffffff','#f5ddaa','#eeaa55','#cc7722','#993300'], N=256)

def RdBu_cmap():
    return LinearSegmentedColormap.from_list('RdBu_r',
        ['#003366','#0055aa','#2299cc','#66ccee','#ffffff',
         '#f5ddaa','#eeaa55','#cc7722','#993300'], N=256)

# Standard 10–20 2D coordinates from MNE standard_1020 montage
# Keep EXACTLY the same coordinates as generate_eeglab_topomaps.py so all scalp maps
# share one head geometry. The previous hand-written grid was over-normalized and made
# electrodes cluster near the center like freckles.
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

# 任务映射
TASK_CODE = {
    'T01':('L','MI'),'T02':('L','MI'),
    'T03':('L','VMI'),'T04':('L','VMI'),
    'T05':('L','REAL'),'T06':('L','REAL'),
    'T07':('R','MI'),'T08':('R','MI'),
    'T09':('R','VMI'),'T10':('R','VMI'),
    'T11':('R','REAL'),'T12':('R','REAL')
}

def bandpass(data, sf, fmin, fmax, order=4):
    """对 (n_trials, n_times, n_chs) 数据带通 — 沿时间维度滤波"""
    from scipy.signal import butter, filtfilt
    nyq = sf / 2
    b, a = butter(order, [max(fmin/nyq,0.001), min(fmax/nyq,0.999)], btype='band')
    # data: (n_trials, n_times, n_chs) — filter along time axis (axis=1)
    n_trials, n_times, n_chs = data.shape
    flat = data.reshape(-1, n_times)   # (n_trials*n_chs, n_times)
    filt = filtfilt(b, a, flat, axis=-1)  # filter along time
    return filt.reshape(n_trials, n_chs, n_times).transpose(0, 2, 1)  # back to (n_trials, n_times, n_chs)

def compute_topo(ep_data, sf, times, fmin, fmax, t_window, bline=(-1,0)):
    """
    ep_data: (n_trials, n_chs, n_times) — MNE format
    t_window: (t_start, t_end) in seconds
    bline: baseline window in seconds
    返回: (n_chs,) 平均 ERD% across trials
    """
    # MNE: (n_trials, n_chs, n_times) → transpose to (n_trials, n_times, n_chs)
    data = np.transpose(ep_data, (0, 2, 1))
    filt = bandpass(data, sf, fmin, fmax)  # (n_trials, n_times, n_chs)
    pow_sig = filt ** 2                       # (n_trials, n_times, n_chs)

    # Time masks (work on n_times axis)
    b_mask = (times >= bline[0]) & (times <= bline[1])
    w_mask = (times >= t_window[0]) & (times <= t_window[1])

    pow_bl = pow_sig[:, b_mask, :].mean(axis=1)       # (n_trials, n_chs)
    pow_wd = pow_sig[:, w_mask, :].mean(axis=1)       # (n_trials, n_chs)
    pct = 100 * (pow_wd - pow_bl) / (pow_bl + 1e-10) # (n_trials, n_chs)
    return pct.mean(axis=0)                             # (n_chs,)


def load_subject(sub_id):
    """加载一个被试的 epoched 数据"""
    files = glob.glob(f'{DATA_DIR}/{sub_id}_epoched_8-30_auto90.set')
    if not files:
        return None
    ep = mne.read_epochs_eeglab(files[0], verbose=False)
    data = ep.get_data()        # (n_trials, n_chs, n_times)
    ev_ids = list(ep.event_id.keys())
    # 去掉 _task 后缀
    ev_map = {k.replace('_task',''): k for k in ev_ids}
    times = ep.times
    sf = ep.info['sfreq']
    # 按任务分组
    by_task = {}
    for code, (hand, modality) in TASK_CODE.items():
        key = f'{hand} {modality}'  # e.g. 'L MI'
        if code in ev_map:
            mask = ep.events[:, 2] == ep.event_id[ev_map[code]]
            by_task.setdefault(key, []).append(data[mask])
    # 合并同类
    for k in by_task:
        by_task[k] = np.concatenate(by_task[k], axis=0) if len(by_task[k]) > 1 else by_task[k][0]
    return by_task, times, sf


def draw_topo(ax, power, vmin, vmax, title='', cmap=None):
    """Draw a scalp topomap using the same standard geometry as A.1–A.7."""
    from scipy.interpolate import Rbf
    from matplotlib.patches import Circle, Polygon, Arc
    cmap = cmap or erd_cmap()

    grid_n = 300
    gi = np.linspace(-1.08, 1.08, grid_n)
    gj = np.linspace(-1.08, 1.08, grid_n)
    X, Y = np.meshgrid(gi, gj)

    # RBF interpolation over the full MNE-standard 10–20 head coordinates.
    # The previous implementation normalized all channels into [-0.45, 0.45],
    # causing electrodes to cluster near the center and look like freckles.
    rbf = Rbf(NX, NY, power, function='multiquadric', smooth=0.10)
    Z = rbf(X, Y)

    outer_mask = X**2 + Y**2 > 0.95**2
    Z[outer_mask] = np.nan
    mask = X**2 + Y**2 > 1.02**2
    Zm = np.ma.array(Z, mask=mask)

    ax.contourf(X, Y, Zm, levels=np.linspace(vmin, vmax, 25),
                cmap=cmap, extend='both', antialiased=True)

    # Head outline, nose, ears — same geometry as generate_eeglab_topomaps.py
    ax.add_patch(Circle((0,0), 1.0, fill=False, lw=1.4, ec='#444', zorder=10))
    ax.add_patch(Polygon([[-0.07,0.99],[0,1.12],[0.07,0.99]], closed=False,
                         fill=False, lw=1.2, ec='#444', joinstyle='round', zorder=11))
    for ex, ey in [(-1.09,-0.08),(1.09,-0.08)]:
        ax.add_patch(Arc((ex,ey), 0.14, 0.14, theta1=30, theta2=150,
                         lw=1.1, ec='#444', zorder=11))

    # Electrode dots: small and unobtrusive; no labels in dense multi-panel figures.
    ax.scatter(NX, NY, s=7, c='white', edgecolors='#444', zorder=12, linewidths=0.35, alpha=0.75)
    ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.14, 1.22)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title, fontsize=9, pad=2)


# ═══════════════════════════════════════════════════════════════════════════
# 收集所有被试
# ═══════════════════════════════════════════════════════════════════════════
import re
sub_ids = sorted(list(set([
    re.sub('_epoched.*', '', os.path.basename(f))
    for f in glob.glob(f'{DATA_DIR}/*_epoched_8-30_auto90.set')
])))
print(f'找到 {len(sub_ids)} 名被试: {sub_ids}')

subjects_data = []
for sid in sub_ids:
    res = load_subject(sid)
    if res:
        subjects_data.append((sid, res))

# ═══════════════════════════════════════════════════════════════════════════
# 新图1：三频段（Theta/Mu/Beta）多条件头皮总览图
# 数据是 8-30 Hz，但我们可以分三个子带
# ═══════════════════════════════════════════════════════════════════════════
print('\n生成图1：三频段头皮总览图 ...')
bands = [('Theta', 4, 8), ('Mu', 8, 13), ('Beta1', 13, 20), ('Beta2', 20, 30)]
# 注：数据本身是 8-30 Hz，只能在内部做子带划分
# 实际可用窗口：mu=8-13, beta1=13-20, beta2=20-30
# 加上一个 "全频段 8-30" 作为参考

conditions = ['L MI', 'R MI', 'L VMI', 'R VMI', 'L REAL', 'R REAL']
TWINDOW = (2.0, 3.0)   # 运动执行期

def compute_grand(power_list):
    arr = np.array(power_list)
    return arr.mean(axis=0), arr.std(axis=0)

fig, axes = plt.subplots(4, 6, figsize=(18, 13))
fig.suptitle('Motor Imagery EEG — Four-Band Scalp Topomap Summary\n'
             'Grand Average (n=13) | Window: 2–3 s (Motor Execution) | Baseline: −1–0 s',
             fontsize=12, fontweight='bold', y=1.01)

inner_bands = [('8–30 Hz\n(All band)', 8, 30),
               ('Mu\n8–13 Hz', 8, 13),
               ('Beta1\n13–20 Hz', 13, 20),
               ('Beta2\n20–30 Hz', 20, 30)]

for row, (bname, fmin, fmax) in enumerate(inner_bands):
    # Collect all power values for this band to determine dynamic color range
    all_band_vals = []
    for col, cond in enumerate(conditions):
        for sid, (by_task, times, sf) in subjects_data:
            if cond in by_task:
                ep_data = by_task[cond]
                pow_arr = compute_topo(ep_data, sf, times, fmin, fmax, TWINDOW)
                all_band_vals.append(pow_arr)
    if all_band_vals:
        all_arr = np.concatenate(all_band_vals)
        # Use 2nd and 98th percentile to avoid outliers, plus 10% headroom
        vmin = np.percentile(all_arr, 2) * 1.12
        vmax = np.percentile(all_arr, 98) * 1.12
        # Ensure vmax > vmin
        if vmax <= vmin:
            vmin = all_arr.min() * 1.1
            vmax = all_arr.max() * 1.1
    else:
        vmin, vmax = -80, 80

    for col, cond in enumerate(conditions):
        all_pow = []
        for sid, (by_task, times, sf) in subjects_data:
            if cond in by_task:
                ep_data = by_task[cond]  # (n_trials, n_chs, n_times)
                pow_arr = compute_topo(ep_data, sf, times, fmin, fmax, TWINDOW)
                all_pow.append(pow_arr)
        if all_pow:
            avg, _ = compute_grand(all_pow)
        else:
            avg = np.zeros(32)
        draw_topo(axes[row, col], avg, vmin, vmax,
                  title=f'{cond}' if row == 0 else '', cmap=erd_cmap())
        if col == 0:
            axes[row, col].annotate(bname, xy=(0.02, 0.97), xycoords='axes fraction',
                                    fontsize=9, va='top', fontweight='bold', color='#1f5878')

plt.tight_layout()
plt.savefig(f'{FIG}/figA_three_band_overview.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('  ✓ figA_three_band_overview.png')


# ═══════════════════════════════════════════════════════════════════════════
# 新图2：VMI vs MI 差异波地形图（突出顶叶视觉-空间网络）
# ═══════════════════════════════════════════════════════════════════════════
print('\n生成图2：VMI vs MI 差异波地形图 ...')

fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
fig.suptitle('VMI vs MI Difference Wave — Extra Parietal Involvement in Visual Motor Imagery\n'
             'Warm colors = MI stronger (more ERD) | Cool colors = VMI stronger | Grand avg n=13',
             fontsize=11, fontweight='bold', y=1.02)

time_windows = [
    (0.0, 0.8, 'Planning\n0–0.8 s'),
    (0.8, 1.8, 'Preparation\n0.8–1.8 s'),
    (1.8, 2.8, 'Execution\n1.8–2.8 s'),
    (2.8, 3.8, 'Late\n2.8–3.8 s'),
]

for row, hand in enumerate(['L', 'R']):
    for col, (t0, t1, wname) in enumerate(time_windows):
        mi_pow, vmi_pow = [], []
        for sid, (by_task, times, sf) in subjects_data:
            if f'{hand} MI' in by_task and f'{hand} VMI' in by_task:
                ep_mi  = by_task[f'{hand} MI']
                ep_vmi = by_task[f'{hand} VMI']
                mi_pow.append(compute_topo(ep_mi,  sf, times, 8, 13, (t0, t1)))
                vmi_pow.append(compute_topo(ep_vmi, sf, times, 8, 13, (t0, t1)))
        if mi_pow and vmi_pow:
            mi_avg,  _ = compute_grand(mi_pow)
            vmi_avg, _ = compute_grand(vmi_pow)
            diff = mi_avg - vmi_avg  # MI - VMI: 正=M I更强
        else:
            diff = np.zeros(32)
        ax = axes[row, col]
        v_abs = max(abs(diff.min()), abs(diff.max()), 5)
        draw_topo(ax, diff, -v_abs, v_abs, title=f'{hand} {wname}',
                  cmap=LinearSegmentedColormap.from_list('RdBu',
                      ['#003366','#0055aa','#2299cc','#66ccee','#ffffff',
                       '#f5ddaa','#eeaa55','#cc7722','#993300']))
        # 标注 C3/C4 位置
        c3_idx = CHAN_LABELS.index('C3')
        c4_idx = CHAN_LABELS.index('C4')
        ax.annotate('C3', xy=(NX[c3_idx], NY[c3_idx]), fontsize=7,
                   ha='center', color='gray')
        ax.annotate('C4', xy=(NX[c4_idx], NY[c4_idx]), fontsize=7,
                   ha='center', color='gray')

plt.tight_layout()
plt.savefig(f'{FIG}/figA_vmi_mi_diffwave.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('  ✓ figA_vmi_mi_diffwave.png')


# ═══════════════════════════════════════════════════════════════════════════
# 新图3：每被试 mu 节律 ERD 对比（类似 fig_per_subject_erd 但更紧凑）
# 改用条形图形式，展示 C3 vs C4 对侧化
# ═══════════════════════════════════════════════════════════════════════════
print('\n生成图3：每被试 C3/C4 mu ERD 条形对比图 ...')

c3_idx = CHAN_LABELS.index('C3')
c4_idx = CHAN_LABELS.index('C4')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Per-Subject C3 vs C4 Mu ERD — Left vs Right Hand MI\n'
             'Baseline: −1–0 s | Window: 2–3 s | ERD% (negative = activation)',
             fontsize=12, fontweight='bold')

for ax, (hand, cond_key) in zip(axes, [('L MI', 'L MI'), ('R MI', 'R MI')]):
    c3_vals, c4_vals = [], []
    labels = []
    for sid, (by_task, times, sf) in subjects_data:
        if cond_key in by_task:
            ep_data = by_task[cond_key]
            pow_arr = compute_topo(ep_data, sf, times, 8, 13, (2.0, 3.0))
            c3_vals.append(pow_arr[c3_idx])
            c4_vals.append(pow_arr[c4_idx])
            labels.append(sid.replace('sub', 'S'))
    x = np.arange(len(labels))
    width = 0.35
    bars1 = ax.bar(x - width/2, c3_vals, width, label='C3 (Left hemisphere)',
                   color='#1f5878', alpha=0.8)
    bars2 = ax.bar(x + width/2, c4_vals, width, label='C4 (Right hemisphere)',
                   color='#cc7722', alpha=0.8)
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xlabel('Subject', fontsize=10)
    ax.set_ylabel('ERD% (baseline −1–0 s)', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=9)
    hand_label = 'Left' if 'L' in cond_key else 'Right'
    ax.set_title(f'{hand_label} Hand MI\n'
                 f'C3={np.mean(c3_vals):.1f}%, C4={np.mean(c4_vals):.1f}% (group avg)',
                 fontsize=10)

    # 标注对侧化
    # 如果是左手 MI，C4 应该 ERD 更强（右侧半球被激活）→ C4 < C3
    if 'L' in cond_key:
        diff_label = f'C3−C4 = {np.mean(c3_vals)-np.mean(c4_vals):.1f}% (expected positive for L MI)'
    else:
        diff_label = f'C4−C3 = {np.mean(c4_vals)-np.mean(c3_vals):.1f}% (expected positive for R MI)'
    ax.set_xlabel(f'{diff_label}', fontsize=8, color='#555')

plt.tight_layout()
plt.savefig(f'{FIG}/figA_per_subject_C3C4_ERD.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print('  ✓ figA_per_subject_C3C4_ERD.png')

print('\n✅ 所有补充图生成完成！')
