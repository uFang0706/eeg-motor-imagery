#!/usr/bin/env python3
"""
Generate TFR figures using per-trial RMS band power.
Key fix: compute power per-trial first, THEN average across trials.
Averaging the signal first then squaring washes out ERD effects.
"""
import os, warnings, numpy as np, matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
import mne
from scipy.signal import butter, filtfilt

OUT = "/Users/yuwan/code/eeg/figures"
SUBJECTS = ['sub001','sub002','sub003','sub007','sub008','sub011',
            'sub012','sub013','sub015','sub06','sub08']

matplotlib = __import__('matplotlib')
matplotlib.use('Agg')

def butter_bandpass(low, high, fs, order=4):
    nyq = fs / 2.0
    b, a = butter(order, [max(low/nyq,0.001), min(high/nyq,0.999)], btype='band')
    return b, a

def load_lr_epochs(sid):
    fpath = f"/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched/{sid}_epoched_8-30_auto90.set"
    if not os.path.exists(fpath): return None, None
    ep = mne.io.read_epochs_eeglab(fpath, verbose=False)
    left_mask  = np.isin(ep.events[:,2], [1,2,3,4,5,6])
    right_mask = np.isin(ep.events[:,2], [7,8,9,10,11,12])
    left_data  = ep[left_mask].get_data()  if left_mask.sum()  >= 3 else None
    right_data = ep[right_mask].get_data() if right_mask.sum() >= 3 else None
    info = ep.info.copy(); tmin = ep.tmin
    L = mne.EpochsArray(left_data,  info, tmin=tmin, verbose=False) if left_data  is not None else None
    R = mne.EpochsArray(right_data, info, tmin=tmin, verbose=False) if right_data is not None else None
    return L, R

all_L, all_R = [], []
for sid in SUBJECTS:
    L, R = load_lr_epochs(sid)
    if L is not None: all_L.append(L)
    if R is not None: all_R.append(R)

Ldata = np.concatenate([e.get_data() for e in all_L], axis=0)
Rdata = np.concatenate([e.get_data() for e in all_R], axis=0)
info  = all_L[0].info.copy()
times = all_L[0].times
sf    = info['sfreq']
C3i   = all_L[0].ch_names.index('C3')
C4i   = all_L[0].ch_names.index('C4')
Czi   = all_L[0].ch_names.index('Cz')
print(f"Left={len(Ldata)} trials, Right={len(Rdata)} trials")

def rms_ersp_per_trial(data, ch_idx, fmin, fmax, win_samp=100, step_samp=20):
    """
    Compute ERSP using per-trial RMS band power, then averaged.
    This preserves ERD effects unlike mean-then-square approach.
    Returns: (t_centers, db_array) in dB relative to baseline.
    """
    if data.ndim == 3:
        sig = data[:, ch_idx, :]   # (n_trials, n_times)
    else:
        sig = data

    n_trials, n_times = sig.shape
    b, a = butter_bandpass(fmin, fmax, sf)

    # ── Baseline: filter each trial, then compute RMS per trial ──
    t_b = (times >= -1.0) & (times <= 0.0)
    filt_b = np.zeros((n_trials, t_b.sum()))
    for i in range(n_trials):
        filt_b[i] = filtfilt(b, a, sig[i, t_b])
    # Per-trial baseline power, then average
    pwr_b_per_trial = (filt_b ** 2).mean(axis=1)        # (n_trials,)
    pwr_b = pwr_b_per_trial.mean()                       # scalar

    # ── Sliding windows: per-trial RMS → average → dB ──
    n_windows = (n_times - win_samp) // step_samp + 1
    t_centers = np.array([times[step_samp * i] for i in range(n_windows)])
    db_values = []

    for i in range(n_windows):
        t0 = i * step_samp
        t1 = min(t0 + win_samp, n_times)
        Xw = sig[:, t0:t1]                               # (n_trials, win_samp)
        filt_w = np.zeros_like(Xw)
        for j in range(n_trials):
            filt_w[j] = filtfilt(b, a, Xw[j])
        # Per-trial power, then average
        pwr_w_per_trial = (filt_w ** 2).mean(axis=1)    # (n_trials,)
        pwr_w = pwr_w_per_trial.mean()                   # scalar mean power
        db_values.append(10 * np.log10(pwr_w / (pwr_b + 1e-12)))

    return t_centers, np.array(db_values)

# ── Figure 1: Spectrogram (Left vs Right at C3, Cz, C4) ──────────────────────
print("Generating spectrogram (fig12)...")
freq_bands = [
    ('Theta', 4, 8),
    ('Mu',    8, 13),
    ('Beta1', 13, 20),
    ('Beta2', 20, 30),
]
ch_info = [('C3', C3i), ('Cz', Czi), ('C4', C4i)]

fig, axes = plt.subplots(3, 3, figsize=(16, 11))
fig.suptitle("Time-Frequency Power Spectrogram: Left vs Right Motor Imagery\n"
             "(dB relative to baseline −1~0 s)", fontsize=13, fontweight='bold')

for row, (cond_data, cond_name) in enumerate([(Ldata, 'Left Hand MI'), (Rdata, 'Right Hand MI')]):
    for col, (ch_name, ch_idx) in enumerate(ch_info):
        ax = axes[row, col]
        all_tf, band_labels = [], []
        for bname, fmin, fmax in freq_bands:
            tc, db = rms_ersp_per_trial(cond_data, ch_idx, fmin, fmax, win_samp=100, step_samp=20)
            all_tf.append(db)
            band_labels.append(bname)
        # Combine into full TFR matrix
        n_bins_per_band = 20
        tf_full = []
        for db in all_tf:
            repeated = np.tile(db, (n_bins_per_band, 1))
            tf_full.append(repeated)
        tf_matrix = np.concatenate(tf_full, axis=0)
        tf_plot = tf_matrix[:, ::4]
        t_plot = tc[::4]
        f_labels = []
        pos = 0
        for (bname, _, _), arr in zip(freq_bands, all_tf):
            f_labels.append((pos + len(arr)//2, bname))
            pos += len(arr)
        # Use symmetric colormap centered on 0; range = max(|2nd pct|, |98th pct|)
        v_abs = max(abs(np.percentile(tf_plot, 2)), abs(np.percentile(tf_plot, 98)), 1.0)
        im = ax.imshow(tf_plot, aspect='auto', cmap='RdBu_r',
                       extent=[t_plot[0], t_plot[-1], 0, tf_matrix.shape[0]],
                       origin='lower', vmin=-v_abs, vmax=v_abs)
        ax.axvline(0, color='black', lw=0.8, ls='--')
        ax.set_xlabel('Time (s)')
        if col == 0:
            ax.set_ylabel(f'{cond_name}\nFreq bin')
        ax.set_title(f'{cond_name} @ {ch_name}', fontsize=10)
        plt.colorbar(im, ax=ax, label='dB', shrink=0.8)
        tick_positions = [p for p, _ in f_labels]
        tick_labels = [l for _, l in f_labels]
        ax.set_yticks([p + n_bins_per_band//2 for p in tick_positions])
        ax.set_yticklabels(tick_labels)

# Row 3: Difference wave
for col, (ch_name, ch_idx) in enumerate(ch_info):
    ax = axes[2, col]
    all_tf_diff = []
    for bname, fmin, fmax in freq_bands:
        tc_L, db_L = rms_ersp_per_trial(Ldata, ch_idx, fmin, fmax, win_samp=100, step_samp=20)
        tc_R, db_R = rms_ersp_per_trial(Rdata, ch_idx, fmin, fmax, win_samp=100, step_samp=20)
        all_tf_diff.append(db_R - db_L)

    n_bins_per_band = 20
    tf_full_diff = []
    for db_diff in all_tf_diff:
        repeated = np.tile(db_diff, (n_bins_per_band, 1))
        tf_full_diff.append(repeated)
    tf_matrix_diff = np.concatenate(tf_full_diff, axis=0)
    tf_plot = tf_matrix_diff[:, ::4]
    v_diff = max(abs(np.percentile(tf_plot, 2)), abs(np.percentile(tf_plot, 98)), 0.5)
    im = ax.imshow(tf_plot, aspect='auto', cmap='RdBu_r',
                   extent=[tc_L[::4][0], tc_L[::4][-1], 0, tf_matrix_diff.shape[0]],
                   origin='lower', vmin=-v_diff, vmax=v_diff)
    ax.axvline(0, color='black', lw=0.8, ls='--')
    ax.set_xlabel('Time (s)')
    if col == 0:
        ax.set_ylabel('Right − Left\nFreq bin')
    ax.set_title(f'R − L Diff @{ch_name}', fontsize=10)
    plt.colorbar(im, ax=ax, label='dB', shrink=0.8)
    tick_positions = []
    pos = 0
    for i, (bname, _, _) in enumerate(freq_bands):
        tick_positions.append(pos + n_bins_per_band//2)
        pos += n_bins_per_band
    ax.set_yticks(tick_positions)
    ax.set_yticklabels([b for b,_,__ in freq_bands])

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f'{OUT}/fig12_spectrogram.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved fig12_spectrogram.png")

# ── Figure 2: ERD/ERS time course by frequency band ─────────────────────────
print("Generating ERD/ERS heatmap (fig11)...")
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("ERD/ERS Time Course by Frequency Band at C3/Cz/C4\n"
             "Left (blue) vs Right (red) Motor Imagery — dB rel. baseline", fontsize=12, fontweight='bold')

bands_for_plot = [
    ('Theta (4–8 Hz)',    4,  8,  'steelblue'),
    ('Mu (8–13 Hz)',      8,  13, '#2E86AB'),
    ('Beta1 (13–20 Hz)', 13, 20, '#E94F37'),
    ('Beta2 (20–30 Hz)', 20, 30, '#8E44AD'),
]

for row, (cond_data, color, label) in enumerate([(Ldata, 'steelblue', 'Left'), (Rdata, 'firebrick', 'Right')]):
    for col, (bname, fmin, fmax, color2) in enumerate(bands_for_plot):
        ax = axes[row, col]
        for ch_name, ch_idx in ch_info:
            tc, db = rms_ersp_per_trial(cond_data, ch_idx, fmin, fmax, win_samp=100, step_samp=20)
            ax.plot(tc, db, color=color2, alpha=0.7, lw=1.5, label=ch_name)
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        ax.axvline(0, color='black', lw=0.8, ls='--')
        ax.fill_between(tc, 0, np.minimum(db, 0), color='blue', alpha=0.2, label='ERD')
        ax.fill_between(tc, 0, np.maximum(db, 0), color='red', alpha=0.2, label='ERS')
        # Set ylim dynamically from actual data
        all_db = []
        for ch_name, ch_idx in ch_info:
            tc, db = rms_ersp_per_trial(cond_data, ch_idx, fmin, fmax, win_samp=100, step_samp=20)
            all_db.extend(db)
        v_abs = max(3, np.percentile(np.abs(all_db), 95))
        ax.set_ylim(-v_abs * 1.1, v_abs * 0.6)
        ax.set_xlim(-1, 4)
        ax.set_xlabel('Time (s)')
        if col == 0:
            ax.set_ylabel('dB change from baseline')
        ax.set_title(f'{label}: {bname}', fontsize=10)

handles = [plt.Line2D([0],[0], color='steelblue', lw=2, label='Left'),
           plt.Line2D([0],[0], color='firebrick', lw=2, label='Right')]
axes[0,0].legend(handles=handles, loc='lower right', fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUT}/fig11_freq_time_heatmap.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"  Saved fig11_freq_time_heatmap.png")
print("Done!")
