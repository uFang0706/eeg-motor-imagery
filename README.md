# EEG Motor Imagery Classification — 运动想象脑电分类分析

**作者：方瑜 (Fang Yu)** | **GitHub：[@uFang0706](https://github.com/uFang0706)**

基于 EEGLAB/MATLAB 的 13 被试左/右手运动想象（MI）与视觉运动想象（VMI）脑电分类完整分析流水线。

---

## 项目架构

```
eeg-motor-imagery/
│
├── 预处理层（EEGLAB/MATLAB）
│   ├── batch_process_recommended_to_ica.m    # 批量 ICA 预处理
│   ├── batch_postica_to_epoched_auto90.m      # ICA 后分段（auto90）
│   └── filter_fast.m / filtfilt_fast.m        # 自定义滤波函数
│
├── 分析层（CSP + 分类 + 统计）
│   ├── windowed_fbcsp_auto90.m                # ★ 主流水线：FBCSP + LOSO CV + 排列检验
│   ├── permutation_fixed_csp_auto90.m         # 排列检验（200 次）
│   ├── csp_time_windows.m                     # 三时期+总时期 CSP 地形图
│   ├── csp_all_one_figure_v2.m                # 全窗口 13 被试 CSP 图
│   ├── csp_pattern_topomaps_auto90.m          # CSP 空间模式 topomap
│   ├── fine_window_timecourse_csp_auto90.m    # 精细滑动时间窗口
│   └── focused_best_window_csp_analysis_auto90.m  # 最优窗口分析
│
├── 可视化层（Python — EEGLAB 风格地形图）
│   ├── generate_eeglab_topomaps.py            # ★ 2D 头皮地形图生成
│   ├── generate_extra_topomaps.py             # 补充地形图
│   ├── generate_extra_scalp_maps.py           # 头皮图补充
│   ├── generate_per_subject_diffwave.py       # 每被试差异波
│   ├── generate_tfr_figures.py                # 时频热力图
│   ├── lateralization_analysis.py             # 侧化分析
│   ├── lateralization_time_analysis.py        # 侧化时间进程
│   └── lr_lateralization_index.py             # LI 指数
│
├── 报告层
│   ├── build_chinese_report_v11.py            # ★ 中文完整报告生成（ReportLab → PDF）
│   └── eeg_classification_full_v2.tex         # LaTeX 英文版
│
├── 输出
│   ├── figures/           # 所有图片（含 MATLAB 和 Python 生成）
│   ├── manuscript/         # 报告 PDF 输出
│   └── derivatives/       # gitignored — EEGLAB 中间数据
│
└── README.md
```

---

## 数据流向

```
原始 EEG (.bdf)
    │
    ▼ EEGLAB/auto90 预处理
┌──────────────────────────────────┐
│ ICA 清洗 → bandpass 8-30Hz       │
│ 分段 → 基线校正                   │
└──────────────┬───────────────────┘
               │
    ┌──────────┴──────────┐
    ▼                     ▼
 MATLAB CSP            Python 可视化
 (windowed_fbcsp)      (generate_eeglab_topomaps)
    │                     │
    ├─ CSP 空间模式       ├─ 头皮地形图 (mu/beta)
    ├─ LOSO 分类          ├─ ERD/ERS 时间曲线
    ├─ 排列检验           ├─ 时频热力图
    └─ 精细时间窗口       └─ 侧化分析
         │                     │
         └──────────┬──────────┘
                    ▼
           build_chinese_report_v11.py
                    │
                    ▼
            中文完整报告 PDF
```

---

## 关键结果

| 分类任务 | 频段/窗口 | bACC | p 值 | z 分数 | 效应强度 |
|---------|----------|------|------|--------|---------|
| **MI vs VMI** | 8–30 Hz, 0–0.8s | **0.632** | <0.005 | 6.18 ★★ | 强 |
| VMI vs REAL | 8–30 Hz, 0–0.8s | 0.590 | <0.005 | 2.89 | 中等 |
| Left vs Right (mu) | 8–13 Hz, 2.2–3.2s | 0.572 | ≈0.12 | 1.18 | 弱 (n.s.) |
| Left vs Right (mu) | 8–13 Hz, 0.4–1.2s | 0.554 | 0.005 | 2.82 | 中等 |

- ★★ **MI vs VMI 是最强分类对**（z=6.18），两者共享运动系统但 VMI 额外涉及视觉-空间表征
- Mu 节律（8–13 Hz）是 Left vs Right 分类最稳定的特征来源
- Beta 节律在当前窗口未显示稳定侧化

---

## 图片清单（按报告出现顺序）

### 正文部分
| # | 图片 | 生成方式 | 内容 |
|---|------|---------|------|
| 1 | fig_erd_bar.png | Python | C3/C4 mu ERD 幅度条图 |
| 2 | fig_erd_full_timecourse.png | Python | C3/C4/Cz ERD/ERS 时间曲线 |
| 3 | fig11_freq_time_heatmap.png | Python | 四频段时频热力图 |
| 4 | fig12_spectrogram.png | Python | C3 时频功率谱 |
| 5 | figA1_mu_band_topomaps.png | Python | mu 节律头皮地形图 |
| 6 | figA2_beta_band_topomaps.png | Python | beta 节律头皮地形图 |
| 7 | MI_vs_VMI_*_patterns.png | **MATLAB** | MI vs VMI CSP 空间模式 |
| 8 | VMI_vs_REAL_*_patterns.png | **MATLAB** | VMI vs REAL CSP 空间模式 |
| 9 | Left_vs_Right_*_patterns.png | **MATLAB** | Left vs Right CSP 空间模式 |
| 10 | permutation_null_dist.png | **MATLAB** | 排列检验零分布 |
| 11 | timecourse_all_tasks.png | **MATLAB** | 精细时间窗口分类曲线 |
| 12 | fig3_frequency_bands.png | Python | 频段比较柱状图 |
| 13 | fig4_channel_discriminability.png | Python | 通道辨别力地形图 |
| 14 | fig5_lateralization_index.png | Python | 侧化指数 LI 时间曲线 |
| 15 | fig6_mi_vmi_comparison.png | Python | CSP 成分数优化 |
| 16 | fig7_csp_spatial_patterns.png | Python | CSP 空间模式汇总 |
| 17 | fig8_classifier_comparison.png | Python | 三分类任务比较 |

### 附录 A
| # | 图片 | 生成方式 | 内容 |
|---|------|---------|------|
| A.3 | figA3_difference_topomaps.png | Python | 差异波地形图（L-R） |
| A.4 | figA4_erd_ers_timecourse.png | Python | C3/C4 ERD/ERS 时间进程 |
| A.5 | figA5_timewindow_topomaps.png | Python | 时间分辨头皮地形图 |
| A.6 | figA6_grand_avg_summary.png | Python | 13 被试总平均地形图 |
| A.7 | figA7_csp_patterns.png | Python | CSP 空间模式补充 |
| A.8 | figA8_per_subject_diffwave_topomaps.png | Python | 每被试 MI-VMI 差异波 |
| A.9 | fig_per_subject_erd.png | Python | 每被试 ERD 条形图 |
| A.10 | figA_three_band_overview.png | Python | 四频段地形图总览 |
| A.11 | figA_vmi_mi_diffwave.png | Python | VMI-MI 差异波 |
| A.12 | figA_per_subject_C3C4_ERD.png | Python | 每被试 C3/C4 mu ERD |
| A.13 | figA13_mu_erd_evolution.png | Python | mu ERD 时间演化 |
| A.14 | figA14_beta_erd_evolution.png | Python | beta ERD/ERS 时间演化 |
| A.15 | figA15_lateralization_scalp.png | Python | C3/C4 对侧化指数头皮图 |

### 附录 B（MATLAB EEGLAB 直接输出）
| # | 图片 | 生成方式 | 内容 |
|---|------|---------|------|
| B.1 | figB1_csp_early_0-1.5s.png | **MATLAB** | 早期 (0–1.5s) CSP 左右手图 |
| B.2 | figB2_csp_mid_1.5-3.0s.png | **MATLAB** | 中期 (1.5–3.0s) CSP 左右手图 |
| B.3 | figB3_csp_late_3.0-4.0s.png | **MATLAB** | 晚期 (3.0–4.0s) CSP 左右手图 |
| B.4 | figB4_csp_full_0-3.8s.png | **MATLAB** | 全时期 (0–3.8s) CSP 左右手图 |
| B.5 | figB5_csp_all_13_v2.png | **MATLAB** | 全窗口 13 被试 CSP 总览 |

---

## 环境要求

### MATLAB 部分
- **MATLAB** R2020b+
- **[EEGLAB](https://sccn.ucsd.edu/eeglab/)** (需要 `topoplot` 等函数)
- 路径：`/Users/yuwan/Documents/MATLAB/eeglab`

### Python 部分
```bash
pip install numpy scipy matplotlib mne reportlab
```

---

## 快速开始

### 1. 预处理（EEGLAB/MATLAB）
```matlab
% 批量 ICA 处理
batch_process_recommended_to_ica

% ICA 后分段
batch_postica_to_epoched_auto90
```

### 2. 主分析流水线
```matlab
% 运行主 CSP + 分类流水线
run('scripts/windowed_fbcsp_auto90.m')
```

### 3. 生成图片
```matlab
% CSP 时间窗口图（附录 B）
run('scripts/csp_time_windows.m')

% CSP 空间模式 topomap
run('scripts/csp_pattern_topomaps_auto90.m')
```

```bash
# Python 地形图
cd scripts
python generate_eeglab_topomaps.py
python generate_extra_topomaps.py
python generate_per_subject_diffwave.py
python generate_tfr_figures.py

# 侧化分析
python lateralization_analysis.py
python lateralization_time_analysis.py
```

### 4. 生成报告
```bash
cd scripts
python build_chinese_report_v11.py
# → manuscript/eeg_analysis_FangYu_v25.pdf
```

---

## 引用

本项目的 CSP 实现参考了以下工作：
- Blankertz et al. (2008). The Berlin Brain-Computer Interface. *IEEE Signal Processing Magazine*
- Lotte & Guan (2011). Regularizing Common Spatial Patterns to Improve BCI Designs. *IEEE TBME*

---

## 许可证

MIT License — 学术研究用途，数据集不公开。
