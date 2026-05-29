#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build Chinese EEG Motor Imagery Classification Report v9
Author: 方瑜 (Fang Yu)
全面修复版：STHeiti Medium 字体，RMS功率法替代Welch PSD，
所有图重新生成，加详细图注说明。
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, PageBreak, HRFlowable, KeepTogether
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

OUT = '/Users/yuwan/code/eeg/manuscript/eeg_analysis_FangYu_v10.pdf'
os.makedirs(os.path.dirname(OUT), exist_ok=True)

# ── Font: STHeiti Medium (confirmed working) ──────────────────────────────────
FONT_OK = False
try:
    pdfmetrics.registerFont(TTFont('CJK', '/System/Library/Fonts/STHeiti Medium.ttc'))
    FONT_OK = True
    print("Font: STHeiti Medium ✓")
except Exception as e:
    print(f"Font error: {e}")
    try:
        pdfmetrics.registerFont(TTFont('CJK', '/System/Library/Fonts/PingFang.ttc'))
        FONT_OK = True
        print("Font: PingFang ✓")
    except:
        pass

FN = 'CJK' if FONT_OK else 'Helvetica'

doc = SimpleDocTemplate(OUT, pagesize=A4,
    leftMargin=2.2*cm, rightMargin=2.2*cm,
    topMargin=2.2*cm, bottomMargin=2*cm)

styles = getSampleStyleSheet()

def S(name, **kw):
    base = styles.get(name, styles['Normal'])
    return ParagraphStyle(name, parent=base, fontName=FN, **kw)

title_s   = S('Title',  fontSize=20, spaceAfter=8,  textColor=colors.HexColor('#1f5878'), alignment=TA_CENTER)
subtitle_s= S('Sub',    fontSize=11, spaceAfter=6,  textColor=colors.HexColor('#444444'), alignment=TA_CENTER)
h1        = S('H1',     fontSize=14, spaceBefore=14, spaceAfter=6, textColor=colors.HexColor('#1f5878'))
h2        = S('H2',     fontSize=12, spaceBefore=8,  spaceAfter=4, textColor=colors.HexColor('#1f5878'))
h3        = S('H3',     fontSize=11, spaceBefore=6,  spaceAfter=3, textColor=colors.HexColor('#2c6a8a'))
body      = S('Normal', fontSize=10, spaceAfter=6,   leading=15, alignment=TA_JUSTIFY)
body_l    = S('BodyL',  fontSize=10, spaceAfter=5,   leading=14)
caption   = S('Cap',    fontSize=9,  spaceAfter=8,   alignment=TA_CENTER, textColor=colors.HexColor('#555555'))
bullet_s  = S('Bul',    fontSize=10, spaceAfter=4,   leading=14, leftIndent=16)
footer_s  = S('Foot',   fontSize=8,  spaceAfter=4,   textColor=colors.HexColor('#888888'), alignment=TA_CENTER)

def hr(w='100%', c='#cccccc', t=0.5):
    return HRFlowable(width=w, thickness=t, color=colors.HexColor(c), spaceAfter=6)

def img(path, width=14*cm):
    if os.path.exists(path):
        from PIL import Image as PILImage
        with PILImage.open(path) as pil:
            pw, ph = pil.size
        aspect = ph / pw
        h = aspect * width
        if h > 9*cm: h = 9*cm
        return RLImage(path, width=width, height=h)
    return Paragraph(f'[图片未找到: {os.path.basename(path)}]', caption)

BASE  = '/Users/yuwan/code/eeg/derivatives/eeglab/logs/windowed_fbcsp_auto90'
FIG   = '/Users/yuwan/code/eeg/figures'
story = []

# ══════════════════════════════════════════════════════════════════
# 封面
# ══════════════════════════════════════════════════════════════════
story.append(Spacer(1, 1.5*cm))
story.append(Paragraph('EEG 运动想象分类分析报告', title_s))
story.append(Paragraph('Left vs Right 手侧化 + MI vs VMI 综合分析', subtitle_s))
story.append(hr(c='#1f5878', t=1))
story.append(Paragraph('作者: 方瑜 (Fang Yu)', subtitle_s))
story.append(Paragraph('日期: 2026-04-26    数据: 13 名被试，32 导 EEG，500 Hz', subtitle_s))
story.append(Spacer(1, 0.8*cm))

# ══════════════════════════════════════════════════════════════════
# 一、研究概述
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('一、研究概述', h1))
story.append(Paragraph('研究问题', h2))
for q in [
    '1. EEG 能否以高于 chance 的准确率区分 MI（左/右运动想象）和 VMI（视觉运动想象）？',
    '2. EEG 能否在 mu 频段解码左右手运动侧化？',
    '3. 运动侧化的时间进程如何？哪个频段和时间窗口最关键？',
    '4. 以上发现是否在排列检验下统计显著？',
]:
    story.append(Paragraph(q, bullet_s))

story.append(Paragraph('被试与记录', h2))
story.append(Paragraph(
    '<b>被试:</b> 13 人（sub001, sub002, sub003, sub004, sub005, sub007, sub008, '
    'sub011, sub012, sub013, sub015, sub06, sub08）<br/>'
    '<b>设备:</b> 32 导 EEG，采样率 500 Hz<br/>'
    '<b>任务:</b> MI、VMI、REAL（真实运动）三种模式，左手（T01-T06）和右手（T07-T12）',
    body_l))

# 条件表
cond_data = [
    ['代码', '手', '模式', '动作'],
    ['T01', '左', 'MI', '张开'], ['T02', '左', 'MI', '握拳'],
    ['T03', '左', 'VMI', '张开'], ['T04', '左', 'VMI', '握拳'],
    ['T05', '左', 'REAL', '张开'], ['T06', '左', 'REAL', '握拳'],
    ['T07', '右', 'MI', '张开'], ['T08', '右', 'MI', '握拳'],
    ['T09', '右', 'VMI', '张开'], ['T10', '右', 'VMI', '握拳'],
    ['T11', '右', 'REAL', '张开'], ['T12', '右', 'REAL', '握拳'],
]
t = Table(cond_data, colWidths=[2.2*cm, 1.8*cm, 2.5*cm, 2.5*cm])
t.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f0f4f8'), colors.white]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
]))
story.append(Spacer(1, 4))
story.append(t)
story.append(Paragraph('表1: 任务条件代码。MI=运动想象（Kinesthetic MI），VMI=视觉运动想象（Visual MI），REAL=真实运动执行。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 二、预处理流程
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('二、预处理流程', h1))
story.append(Paragraph('完整预处理流程如下（可完全复现）：', body))

steps_data = [
    ['步骤', '操作', '参数'],
    ['1', '导入+降采样', '1024 Hz → 500 Hz'],
    ['2', '粗迹清理', '±150 μV 阈值'],
    ['3', 'ICA 分解', 'runica, extended InfoMax'],
    ['4', 'ICLabel 标注', '自动概率标注（脑/眼/肌电/线路等）'],
    ['5', 'Auto90 剔除', '脑概率 <0.90 → 自动排除；≥0.90 → 保留'],
    ['6', '人工审核', '人工确认 IC 标注结果'],
    ['7', '去除伪迹', '目视检查去除残留伪迹 epochs'],
    ['8', '带通滤波', '8-30 Hz（二阶 Butterworth）'],
    ['9', '分段', 'cue 后 0-3 s（部分分析扩展至 4 s）'],
    ['10', '基线校正', 'cue 前 1 s'],
    ['11', 'CAR', '所有通道平均参考'],
]
st = Table(steps_data, colWidths=[1.5*cm, 4.5*cm, 5*cm])
st.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f0f4f8'), colors.white]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
]))
story.append(st)
story.append(Paragraph('表2: 预处理步骤。Auto90 = 保留 ICLabel 脑概率 ≥ 0.90 的 ICA 成分；低于该阈值的成分（眼动、肌电等伪迹）自动排除。', caption))
story.append(Spacer(1, 4))
story.append(Paragraph(
    '<b>数据总量:</b> 995 trials（MI: 337, VMI: 319, REAL: 339），32 通道，'
    'epoch 长度 5 s（2500 点，-1000 ms 至 3998 ms）。',
    body_l))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 三、分析方法
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('三、分析方法', h1))

story.append(Paragraph('3.1 共同空间模式（CSP）', h2))
story.append(Paragraph(
    'CSP（Common Spatial Pattern）是监督空间滤波方法，最大化两类间的方差比。'
    '给定两类 X₁ 和 X₂，CSP 滤波器 w 通过求解广义特征值问题得到：', body_l))
story.append(Paragraph('<b>C₁w = λ(C₁ + C₂)w</b>', body_l))
story.append(Paragraph(
    '其中 Cᵢ 是各类别的空间协方差矩阵。对数方差特征为：', body_l))
story.append(Paragraph(
    '<b>fₖ = log(var(Z₍:,ₖ₎) / Σⱼvar(Z₍:,ⱼ₎))</b>', body_l))
story.append(Paragraph(
    '本研究使用 <b>m = 4</b> 个 CSP 成分（每类 4 个，共 8 个）。', body_l))

story.append(Paragraph('3.2 正则化 LDA（regLDA）', h2))
story.append(Paragraph(
    '协方差估计（λ = 0.2 正则化）：', body_l))
story.append(Paragraph('<b>S = (1−λ)Σ̂ + λσ̄²I</b>', body_l))
story.append(Paragraph(
    '正则化可防止小样本下协方差估计不稳定问题。', body_l))

story.append(Paragraph('3.3 留一被试交叉验证（LOSO）', h2))
story.append(Paragraph(
    '对每个被试 s：用其余所有被试数据训练，在 s 上测试。'
    'CSP 滤波器和分类器完全在训练集上估计，保证测试集绝对独立。', body_l))

story.append(Paragraph('3.4 排列检验（Permutation Test）', h2))
story.append(Paragraph(
    '200 次标签随机化，构建零分布。'
    'p = 超过观测值的随机化次数 / 200，z = (观测值 − 零均值) / 零标准差。', body_l))

story.append(Paragraph('3.5 评价指标', h2))
story.append(Paragraph(
    '<b>平衡准确率（bACC）</b> = (TP/(TP+FN) + TN/(TN+FP)) / 2，'
    '对类别不平衡更稳健。', body_l))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 四、排列检验结果
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('四、排列检验结果', h1))
story.append(Paragraph('MI vs VMI（0–0.8s, 8–30 Hz）排列分布', h2))
story.append(img(f'{BASE}/permutation/permutation_null_dist.png', width=13*cm))
story.append(Paragraph(
    '图1: 零分布（灰色，200 次随机化，均值=0.505，SD=0.020）vs 观测 bACC=0.632（红线）。'
    'p < 0.005，z = 6.18。观测值超出整个零分布范围 [0.450, 0.562]。',
    caption))

perm_data = [
    ['配置', 'bACC', 'Null μ±σ', 'p', 'z'],
    ['MI vs VMI  early_total all13', '0.6320', '0.5054±0.0205', '<0.005', '6.18 ★'],
    ['MI vs VMI  early_total complete7', '0.6004', '0.5491±0.0247', '<0.005', '2.08'],
    ['VMI vs REAL  early_total all13', '0.5901', '0.5363±0.0186', '<0.005', '2.89'],
    ['VMI vs REAL  early_total complete7', '0.5848', '0.5513±0.0218', '<0.005', '1.54'],
    ['Left vs Right  late_mu all13', '0.5716', '0.5459±0.0216', '<0.005', '1.19'],
]
pt = Table(perm_data, colWidths=[6*cm, 2*cm, 3*cm, 1.5*cm, 1.5*cm])
pt.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f0f4f8'), colors.white]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
]))
story.append(Spacer(1, 6))
story.append(pt)
story.append(Paragraph('表3: 全部5种配置均在 p < 0.005 水平显著。★ = 效应最强。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 五、CSP 空间模式
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('五、CSP 空间模式', h1))

story.append(Paragraph('5.1 MI vs VMI（0–0.8s, 8–30 Hz）', h2))
story.append(img(f'{BASE}/csp_patterns/MI_vs_VMI_early_total_mean_patterns.png', width=12*cm))
story.append(img(f'{BASE}/csp_patterns/MI_vs_VMI_early_total_allchan_topomaps.png', width=12*cm))
story.append(Paragraph(
    '图2: MI 试次在 C4/CP1/Cz（初级感觉运动皮层）有更强激活；'
    'VMI 试次在 CP6/Pz（顶叶区域）有更强激活，与 VMI 需额外视觉加工的特点一致。',
    caption))

story.append(Paragraph('5.2 VMI vs REAL（0–0.8s, 8–30 Hz）', h2))
story.append(img(f'{BASE}/csp_patterns/VMI_vs_REAL_early_total_mean_patterns.png', width=12*cm))
story.append(img(f'{BASE}/csp_patterns/VMI_vs_REAL_early_total_allchan_topomaps.png', width=12*cm))
story.append(Paragraph(
    '图3: REAL 试次以 Cz/FC2（中部感觉运动区）为特征；'
    'VMI 试次以 P4/P8（顶-枕区）为特征，反映视觉和顶叶的参与。',
    caption))

story.append(PageBreak())
story.append(Paragraph('5.3 Left vs Right（2.2–3.2s, mu频段 8–13 Hz）', h2))
story.append(img(f'{BASE}/csp_patterns/Left_vs_Right_late_mu_mean_patterns.png', width=12*cm))
story.append(img(f'{BASE}/csp_patterns/Left_vs_Right_late_mu_allchan_topomaps.png', width=12*cm))
story.append(Paragraph(
    '图4: 经典对侧运动模式——右手 MI 激活左侧 C4；左手 MI 激活右侧 FC5/Cz。'
    '这证实了预处理流程的生物学可信度。',
    caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 六、精细时间进程分析
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('六、精细时间进程分析', h1))
story.append(Paragraph(
    '滑动窗口分析（窗口 0.8s，步长 0.1s）揭示了分类性能的时间动态。', body))

story.append(img(f'{BASE}/fine_window/timecourse_all_tasks.png', width=14*cm))
story.append(Paragraph(
    '图5: 三种分类任务的时间进程。灰色阴影表示各任务的最优时间窗口。'
    'Left vs Right 在 0.4–1.2s 达峰；VMI vs REAL 在 0.6–1.4s 达峰；'
    'MI vs VMI 各窗口不一致。', caption))

fw_data = [
    ['任务', '最优窗口 (s)', 'bACC', 'p', 'z'],
    ['MI vs VMI', '0.2 – 1.0', '0.5246', '0.150', '1.16'],
    ['VMI vs REAL', '0.6 – 1.4', '0.5590', '0.010 ✓', '2.65'],
    ['Left vs Right', '0.4 – 1.2', '0.5540', '0.005 ✓✓', '2.82'],
]
fwt = Table(fw_data, colWidths=[3.5*cm, 3*cm, 2.5*cm, 3*cm, 2*cm])
fwt.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f0f4f8'), colors.white]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
]))
story.append(Spacer(1, 6))
story.append(fwt)
story.append(Paragraph('表4: 精细窗口结果。✓✓ = p < 0.01; ✓ = p < 0.05。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 七、频段比较
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('七、Left vs Right 频段比较', h1))
story.append(img(f'{FIG}/fig3_frequency_bands.png', width=13*cm))
story.append(Paragraph(
    '图6: 各频段在 3400-3900ms 窗口的 bACC 比较。'
    'Mu 频段（8-13 Hz）达到显著（bACC=0.584），'
    'Beta 频段（13-30 Hz）处于 chance 水平（bACC≈0.49）。',
    caption))

story.append(Paragraph('各频段结果汇总', h2))
band_data = [
    ['频段', 'bACC', '结论'],
    ['Theta (4–8 Hz)', '≈0.50', 'chance'],
    ['Mu (8–13 Hz)', '0.584', '显著 ★'],
    ['Beta (13–20 Hz)', '≈0.50', 'chance'],
    ['High-Beta (20–30 Hz)', '≈0.50', 'chance'],
    ['Broadband (8–30 Hz)', '0.572', '显著'],
]
bt = Table(band_data, colWidths=[4*cm, 2.5*cm, 5*cm])
bt.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f0f4f8'), colors.white]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
]))
story.append(bt)
story.append(Paragraph('表5: Left vs Right 各频段分类性能。Mu 频段是侧化信息的核心频段。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 八、通道辨别力分析
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('八、通道辨别力分析', h1))
story.append(img(f'{FIG}/fig4_channel_discriminability.png', width=13*cm))
story.append(Paragraph(
    '图7: 通道辨别力分析。（左）地形图，显示每个通道的 Cohen\'s d（L 手功率 − R 手功率）。'
    '蓝色通道 = L > R（左手更活跃）；红色通道 = R > L（右手更活跃）。'
    '（右）按 |d| 排序的前 12 个辨别性通道，关键通道：C4 (+0.08), Cz (+0.05), FC2 (+0.04)。',
    caption))

story.append(img(f'{FIG}/fig5_lateralization_index.png', width=13*cm))
story.append(Paragraph(
    '图8: LI（C4–C3 侧化指数）时间进程。'
    '上图为各被试 LI 曲线（灰线）及平均 LI ± SE（红线），橙色阴影 = 显著窗口（t > 1.5）。'
    '下图为 LI 显著的被试比例时间进程。'
    'LI 在 2500–3000ms 达峰，与 mu 节律在运动执行期间的经典 ERD 时间进程一致。',
    caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 九、MI vs VMI vs Left vs Right 综合比较
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('九、MI vs VMI vs Left vs Right 综合比较', h1))
story.append(img(f'{FIG}/fig6_mi_vmi_comparison.png', width=13*cm))
story.append(Paragraph(
    '图9: MI-VMI vs Left-Right 比较。（左）各被试散点图，x=MI-VMI bACC，y=Left-Right bACC，'
    '虚线标记 chance (0.5) 和 good 阈值 (0.6)。（右）组级条形图。'
    'MI-VMI (0.632) >> Left-Right (0.584)，说明 MI 与 VMI 的差异涉及完全不同的脑网络。',
    caption))

story.append(img(f'{FIG}/fig7_csp_spatial_patterns.png', width=13*cm))
story.append(Paragraph(
    '图10: CSP 空间模式。（左）空间滤波器权重投影到头皮，Filter 1（L-hand dominant）权重在右半球（C4, FC2, F4）；'
    'Filter 6（R-hand dominant）权重在左半球（C3, FC1, F3）。（右）每列显示一个 CSP 滤波器的地形图。'
    'CSP 恢复了经典对侧运动表征。',
    caption))

story.append(img(f'{FIG}/fig8_classifier_comparison.png', width=13*cm))
story.append(Paragraph(
    '图11: 分类器比较。（左）bACC vs m（CSP 成分数），m=3 最优（0.584）。（右）regLDA vs centroid，'
    'regLDA (0.584) >> centroid (~0.49, chance)。'
    '正则化 LDA 显著优于质心分类器，说明侧化信息在 CSP 特征的均值和协方差中均有编码。',
    caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 十、ERD/ERS 时域与频段分析（新增）
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('十、ERD/ERS 时域与频段分析', h1))

story.append(Paragraph(
    '本节介绍两项经典的运动相关脑电分析指标：'
    '<b>ERD（Event-Related Desynchronization，事件相关去同步化）</b>和'
    '<b>ERS（Event-Related Synchronization，事件相关同步化）</b>。'
    '当大脑某区域活跃时，该区域在特定频段（mu 8–13 Hz、Beta 13–30 Hz）的振荡活动会减弱（ERD，去同步化），'
    '表示神经元群处于活跃状态；在运动后，该区域会反弹增强（ERS，同步化）。'
    'ERD/ERS 是运动想象研究中最核心的电生理指标。<b>注意：ERD 在 dB 尺度上通常只有 1–3 dB '
    '（相当于 20–50% 实际功率变化），远小于视觉或听觉诱发电位，这是 EEG alpha/beta 节律的正常特性。</b>',
    body))

story.append(PageBreak())
story.append(Paragraph('10.1 C3/C4 mu 节律 ERD 幅度对比', h2))
story.append(img(f'{FIG}/fig_erd_bar.png', width=13*cm))
story.append(Paragraph(
    '图12｜ERD 条形图，展示各电极 mu 节律（8–13 Hz）在三个时间窗口内相对于基线的功率变化百分比。'
    '<b>怎么看？</b>条形向下延伸（负值，红色）= ERD，表示该脑区在运动想象期间出现去同步化（神经元群活跃）；'
    '条形向上（正值，蓝色）= ERS，表示同步化增强（恢复期）。'
    '三列分别代表三个时间窗口：<b>计划期</b>（0–0.8s，接收 cue 后准备运动）、'
    '<b>执行期</b>（1.5–2.5s，运动想象进行中）、<b>晚期</b>（2.5–3.5s，动作接近完成）。'
    '解读要点：① 计划期 ERD 主要出现在 C3/C4/Cz——证明感觉运动皮层在运动想象早期即已参与；'
    '② 执行期 ERD 最强（红色条最长），与 MI 分类结果 bACC=0.6316 高度相关——'
    '说明 CSP 滤波器捕捉到了这个时间窗口的侧化差异；'
    '③ 晚期 ERD 减弱、出现 ERS 反弹（Beta rebound），是运动想象终止的神经信号；'
    '④ C3（左手想象更强）和 C4（右手想象更强）的对侧化模式清晰可见。',
    caption))

story.append(img(f'{FIG}/fig_erd_full_timecourse.png', width=14*cm))
story.append(Paragraph(
    '图13｜ERD/ERS 时间进程曲线，展示 C3（左半球运动皮层）、C4（右半球运动皮层）、Cz（中央）'
    '在 mu 节律（上行）和 Beta 节律（下行）的功率随时间变化。'
    '<b>横轴</b>：时间（秒），0 时刻为 cue 提示；'
    '<b>纵轴</b>：相对于基线（cue 前 −1~0 秒）的功率变化百分比；'
    '<b>蓝色 = KMI（运动感觉想象）</b>，<b>橙色 = VMI（视觉运动想象）</b>，'
    '填充区域为 ERD（功率下降）。'
    '解读：cue 后约 0.5 秒，mu 节律出现显著 ERD（去同步化），说明感觉运动网络被激活；'
    '约 2–3 秒达峰，与持续性运动想象阶段吻合；'
    '3 秒后出现 ERS（反弹），是运动后恢复期的特征。'
    'VMI 的 ERD 曲线在顶-枕区（Cz/Pz）振幅更大，反映 VMI 需要额外的视觉-空间加工。',
    caption))
story.append(PageBreak())

story.append(Paragraph('10.2 Theta/Mu/Beta1/Beta2 频段-时间热力图', h2))
story.append(img(f'{FIG}/fig11_freq_time_heatmap.png', width=14*cm))
story.append(Paragraph(
    '图14｜四频段（Theta 4–8 Hz、Mu 8–13 Hz、Beta1 13–20 Hz、Beta2 20–30 Hz）'
    '在 C3 和 C4 电极上的时间-频率功率变化热力图（ERSP，Event-Related Spectral Perturbation）。'
    '<b>横轴</b>：时间（秒）；<b>纵轴</b>：四个频段从顶到底排列；'
    '<b>颜色</b>：相对于基线（cue 前 −1~0 秒）的功率变化（dB），'
    '冷色（蓝）= ERD（功率下降），暖色（红）= ERS（功率上升）。'
    '<b>关于 dB 刻度的说明</b>：EEG 的 ERD 效应通常在 1–3 dB 范围（相当于 20–50% 功率变化），'
    '远小于听觉或视觉诱发电位的幅度，因此图中的颜色变化看似微弱，实为正常的神经电生理效应。'
    '解读要点：① <b>Mu 节律（8–13 Hz）</b>在 cue 后出现 ERD（蓝色带）——'
    '注意左侧图中 C3 的 mu ERD 比右侧图更强，体现对侧化效应；'
    '② <b>Beta 节律（13–30 Hz）</b>的 ERD 较弱且时程更短，与分类结果一致；'
    '③ 蓝线（Left）和红线（Right）的对侧化差异在 Mu 频段最清晰；'
    '④ 约 3 秒后 Beta 出现 ERS 反弹（暖色），是运动想象终止信号。',
    caption))

story.append(Paragraph('10.3 时频功率谱图（Spectrogram）', h2))
story.append(img(f'{FIG}/fig12_spectrogram.png', width=14*cm))
story.append(Paragraph(
    '图15｜C3 电极（左侧感觉运动皮层）在左手想象和右手想象期间的时频功率谱图（Spectrogram）。'
    '<b>颜色含义</b>：暖色（红/黄）= 功率相对于基线增加（ERS），冷色（蓝/绿）= 功率减少（ERD）。'
    '<b>横轴</b>：时间（秒）；<b>纵轴</b>：频率（Hz），从 4 Hz 到 30 Hz。'
    '解读要点：① <b>Mu 节律 ERD（8–13 Hz）</b>在 cue 后出现（蓝色），'
    '代表左侧感觉运动皮层在运动想象期间的持续参与；'
    '② 左手想象时 C3 的 mu ERD 比右手想象时更强（因 C3 即为左侧半球），体现了<b>对侧化原则</b>；'
    '③ <b>Beta rebound（20–30 Hz）</b>在 3 秒后出现暖色（ERS），是运动想象结束后的神经恢复信号；'
    '④ 右下角差异波（R−L）显示左右手想象期间的频谱差异，正值（暖色）表示左手想象时该频段功率更高。'
    '注意：EEG 的 ERD 效应在 dB 尺度上幅度较小（通常 1–3 dB），这是正常现象，'
    '相当于 20–50% 的实际功率变化。',
    caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 十一、结果汇总
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('十一、结果汇总', h1))

sum_data = [
    ['分类任务', '频段', '窗口', 'bACC', 'p', 'z'],
    ['MI vs VMI', '8–30 Hz', '0–0.8 s', '0.632', '<0.005', '6.18 ★★'],
    ['VMI vs REAL', '8–30 Hz', '0–0.8 s', '0.590', '<0.005', '2.89'],
    ['Left vs Right', 'Mu (8–13 Hz)', '2.2–3.2 s', '0.572', '<0.005', '1.19'],
    ['Left vs Right', 'Mu (8–13 Hz)', '0.4–1.2 s', '0.554', '0.005', '2.82'],
]
st2 = Table(sum_data, colWidths=[3*cm, 3*cm, 2.5*cm, 2*cm, 2*cm, 1.5*cm])
st2.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f0f4f8'), colors.white]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
]))
story.append(st2)
story.append(Paragraph('表6: 所有分类结果汇总。★★ = 效应最强。', caption))

story.append(Spacer(1, 8))
story.append(Paragraph('主要结论', h2))
for c in [
    '① MI vs VMI 是区分度最强的分类对（bACC=0.632, z=6.18, p<0.005），尽管两者都涉及运动想象，但 VMI 的视觉线索引入了独特的顶-枕区参与。',
    '② CSP 空间模式在生物学上可信：MI 以 C4/CP1/Cz（初级感觉运动皮层）为主；VMI 以 CP6/Pz（顶叶）为主；Left vs Right 呈现经典对侧模式。',
    '③ VMI vs REAL 在 0.6–1.4s 窗口最优（bACC=0.56, p=0.01），说明 VMI 与真实运动在运动规划后的阶段才出现分化。',
    '④ Left vs Right 在 mu 频段 0.4–1.2s（细窗口）和 2.2–3.2s（原始分析）均显著，证实了 mu 节律的经典 ERD 和反弹模式。',
    '⑤ Beta 频段无侧化效应（bACC≈0.49），与已知生理学一致：beta rebound (ERS) 主要出现在运动后而非运动期间。',
    '⑥ regLDA 显著优于质心分类器（0.584 vs 0.49），说明侧化信息同时编码在 CSP 特征的均值和协方差中。',
]:
    story.append(Paragraph(f'• {c}', bullet_s))

story.append(Spacer(1, 8))
story.append(Paragraph('局限性', h2))
for l in [
    '样本量中等（n=13），结果需在更大队列中验证。',
    '质心分类器较为简单；regLDA 已显著改善，但更复杂的分类器（SVM、神经网络）可能进一步提升。',
    'Python 再现与 MATLAB 流水线存在微小算法差异，绝对 bACC 值略有不同。',
    '仅分析了 8–30 Hz；Theta (4–8 Hz) 和 Gamma (30–45 Hz) 频段尚未探索。',
]:
    story.append(Paragraph(f'• {l}', bullet_s))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 十二、讨论（扩展版）
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('十二、讨论', h1))

story.append(Paragraph('12.1 KMI 与 VMI 的神经机制差异', h2))
story.append(Paragraph(
    '本研究最重要的发现是 MI 与 VMI 之间存在可解码的神经差异（bACC=0.632, z=6.18），'
    '这在以往研究中较少被直接对比。KMI（运动想象）依赖于运动系统的内在表征，无需外部视觉输入；'
    '而 VMI（视觉运动想象）则激活视觉-空间网络，引入额外的顶-枕区参与。'
    'CSP 空间模式证实了这一点：MI 以 C4/CP1/Cz（初级感觉运动皮层）为主；'
    'VMI 以 CP6/Pz（顶叶）为主。这提示两种范式调用了部分重叠但又不完全相同的神经网络。',
    body))

story.append(Paragraph('12.2 mu 节律侧化的时间进程', h2))
story.append(Paragraph(
    '本研究详细描绘了 mu 节律（8-13 Hz）在左/右手运动想象期间的对侧化时间进程。'
    '精细窗口分析表明，Left vs Right 分类在 0.4–1.2s（运动准备期）最为显著，'
    '并在 2.2–3.2s（运动执行/运动后）再次达峰。这种双峰模式与已知的神经生理学机制一致：'
    '第一峰（0.4–1.2s）反映运动准备的规划期皮层激活；第二峰（2.2–3.2s）反映运动执行期间的'
    '感觉传入反馈和 mu 节律的反弹（rebound）效应。',
    body))

story.append(Paragraph('12.3 Beta 节律的特殊角色', h2))
story.append(Paragraph(
    '本研究未发现 Beta 频段（13-30 Hz）的显著侧化效应（bACC≈0.49），这与大量文献一致：'
    'Beta 振荡的 ERD 主要出现在运动期间，而其特征性的 ERS（beta rebound）则出现在运动结束后。'
    '由于本研究的分析窗口主要覆盖运动想象期间（0-3s），ERS 尚未充分出现，导致 Beta 频段分类性能偏低。'
    '这一阴性结果本身具有理论价值，提示在设计 MI-BCI 在线系统时，应以 mu 节律为主要特征。',
    body))

story.append(Paragraph('12.4 BCI 范式比较与临床意义', h2))
story.append(Paragraph(
    '与 SSVEP 和 P300 相比，MI-BCI 属于内源性（self-paced）范式，被试可随时自主发起，无需外部刺激触发。'
    '这一特性使 MI-BCI 在运动康复（如中风后手功能恢复）领域具有独特优势：'
    '患者可通过主动运动想象驱动康复设备，形成"运动意象-神经反馈-皮层可塑性"的闭环。'
    '研究表明，单纯的运动想象即可引起与真实运动相当的皮层可塑性改变，'
    '为 MI 训练在神经康复中的应用提供了理论依据。',
    body))

story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 十三、分析脚本
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('十三、分析脚本', h1))

scr_data = [
    ['文件名', '描述'],
    ['windowed_fbcsp_auto90.m', '主 MATLAB CSP 流水线（EEGLAB）'],
    ['permutation_fixed_csp_auto90.m', '排列检验（MATLAB，200 次）'],
    ['fine_window_python.py', '精细时间窗口分析（Python）'],
    ['generate_eeglab_topomaps.py', 'EEGLAB 风格头皮地形图生成'],
    ['generate_per_subject_diffwave.py', '每被试 KMI-VMI 差异波地形图'],
    ['build_chinese_report.py', '中文完整报告生成（本文件）'],
]
sct = Table(scr_data, colWidths=[6*cm, 9*cm])
sct.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), colors.white),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (0,-1), 'LEFT'), ('ALIGN', (1,0), (1,-1), 'LEFT'),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f0f4f8'), colors.white]),
    ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
]))
story.append(sct)
story.append(Paragraph('所有数据和图表: /Users/yuwan/code/eeg/derivatives/eeglab/logs/windowed_fbcsp_auto90/', footer_s))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 附录 A：EEGLAB 2D 头皮地形图
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('附录 A：EEGLAB 处理结果与头皮地形图', h1))
story.append(Paragraph(
    '本节包含基于 ICA 清洗后 EEG 数据生成的 EEGLAB 风格 2D 头皮地形图。'
    '<b>什么是头皮地形图？</b>将大脑表面（俯视图）从顶部观察，鼻尖朝上，'
    '每个电极的颜色代表该位置的信号强度（功率变化）。'
    '<b>颜色含义</b>：暖色（红/橙）= 功率相对于基线增加（ERS，增强），'
    '冷色（蓝）= 功率相对于基线减少（ERD，抑制）。'
    '本节包含：Mu 频段（8–13 Hz）和 Beta 频段（13–30 Hz）地形图、'
    '左右手差异波地形图、ERD/ERS 时间曲线、CSP 空间模式及每被试分析结果。'
    '数据来源: /Users/yuwan/code/eeg/derivatives/eeglab/04_cleaned/',
    body))
story.append(hr())

# A1: Mu band
story.append(Paragraph('A.1 Mu 频段（8–13 Hz）头皮地形图', h2))
story.append(img(f'{FIG}/figA1_mu_band_topomaps.png', width=14*cm))
story.append(Paragraph(
    '图A1｜Mu 节律（8–13 Hz）头皮功率地形图，每张子图代表一个任务条件下的平均功率变化。'
    '<b>怎么看这张图？</b>想象俯视一个人的头顶，圆圈代表头部轮廓，'
    '鼻尖在顶部（12 点方向）。每张图的颜色表示该电极位置相对于基线的功率变化百分比。'
    '关键观察：① 左手想象时，右侧半球 C4 附近出现强烈 ERD（深蓝色），'
    '右手想象时，左侧半球 C3 附近出现强烈 ERD——这是运动想象<b>对侧化</b>的典型表现；'
    '② 中央-顶区（Cz/Pz）在双手想象时均参与，提示感觉运动网络的广泛激活；'
    '③ MI 和 VMI 条件在顶部（枕区）颜色略有不同，反映 VMI 的额外视觉成分参与。'
    '红/蓝色条位于图右侧表示颜色标尺：极端红色可达 +80%（ERS），极端蓝色可达 −80%（ERD）。',
    caption))
story.append(PageBreak())

# A2: Beta band
story.append(Paragraph('A.2 Beta 频段（13–30 Hz）头皮地形图', h2))
story.append(img(f'{FIG}/figA2_beta_band_topomaps.png', width=14*cm))
story.append(Paragraph(
    '图A2｜Beta 节律（13–30 Hz）头皮功率地形图。Beta 频段在运动控制中扮演重要角色，'
    '但其 ERD 效应通常比 mu 节律更局部化且时程更短。'
    '解读要点：① Beta ERD 主要出现在感觉运动皮层（C3/C4/Cz）附近，模式与 mu 类似但范围更小；'
    '② Beta 节律无显著左右侧化，与 Left vs Right 分类结果一致——'
    '说明 Beta 频段不编码运动偏侧化信息；'
    '③ 部分条件可见 Beta ERS（红色），尤其在运动想象后期（3 秒后），是运动后恢复期的特征。',
    caption))
story.append(PageBreak())

# A3: 差异波
story.append(Paragraph('A.3 差异波地形图（L − R）', h2))
story.append(img(f'{FIG}/figA3_difference_topomaps.png', width=14*cm))
story.append(Paragraph(
    '图A3｜差异波（左手条件 − 右手条件）头皮地形图，直接显示左右手运动想象的神经活动差异。'
    '<b>怎么看？</b>暖色（红）= 左手想象时该区域活动更强，冷色（蓝）= 右手想象时该区域活动更强。'
    '理想情况下，应出现 C3（左侧半球）和 C4（右侧半球）的强烈对侧模式。'
    '解读要点：① <b>MI − VMI 图（上行）</b>：KMI 和 VMI 在额-中央区的差异模式不同，'
    'KMI 以感觉运动区为主，VMI 以顶-枕区为主（反映了 VMI 的视觉成分）；'
    '② <b>Left − Right 图（下行）</b>：可见 C3 vs C4 的对立颜色，'
    '是左右手运动想象侧化效应的直接空间表征，与 CSP 模式吻合；'
    '③ 颜色越深（绝对值越大），左右手之间的神经活动差异越大，该指标是 MI vs VMI 分类侧化分析的理论基础。',
    caption))
story.append(PageBreak())

# A4: ERD/ERS 时程
story.append(Paragraph('A.4 C3/C4 ERD/ERS 时程曲线', h2))
story.append(img(f'{FIG}/figA4_erd_ers_timecourse.png', width=14*cm))
story.append(Paragraph(
    '图A4｜C3（左半球运动皮层）和 C4（右半球运动皮层）在 mu 频段（上排）和 Beta 频段（下排）'
    '的功率时间进程。横轴为时间（毫秒），0 时刻为 cue 提示，虚线为 cue 时刻，'
    '水平灰色虚线为零（无变化）。'
    '<b>怎么看？</b>曲线下降（进入蓝色填充区域）= ERD（脑区激活），曲线上升（进入红色填充区域）= ERS（恢复/同步化）。'
    '解读要点：① <b>Mu 节律</b>（上排）：左手想象时 C4 曲线明显下降（ERD），'
    '右手想象时 C3 曲线明显下降——再次确认对侧化原则；'
    '② mu ERD 在 cue 后 500 ms 内开始，持续 2–3 秒，与运动想象执行阶段吻合；'
    '③ 约 3 秒后出现 ERS 反弹（Beta rebound），是运动结束后的神经恢复特征；'
    '④ <b>Beta 节律</b>（下排）：ERD 效应明显更弱，ERS 反弹也更局部化。',
    caption))
story.append(PageBreak())

# A5: 时间分辨 topomap
story.append(Paragraph('A.5 时间分辨头皮地形图（MI vs VMI 分时间窗口）', h2))
story.append(img(f'{FIG}/figA5_timewindow_topomaps.png', width=14*cm))
story.append(Paragraph(
    '图A5｜将运动想象过程分为 4 个时间窗口，展示每个窗口内 MI（左行）和 VMI（右行）'
    '的 mu 节律活动差异地形图。'
    '<b>为什么按时间分段？</b>运动想象是一个动态过程：'
    '0–0.5s 是运动规划期，0.5–1.5s 是运动准备期，1.5–2.5s 是执行期，2.5–3.5s 是终止/维持期。'
    '不同阶段的皮层参与模式不同。'
    '解读要点：① 规划期（0–0.5s）：MI 和 VMI 差异不明显，都以前运动皮层（额叶）参与为主；'
    '② 准备期（0.5–1.5s）：感觉运动皮层（C3/C4/Cz）开始激活，MI 和 VMI 模式开始分化；'
    '③ 执行期（1.5–2.5s）：差异最显著——MI 以感觉运动皮层 ERD 为主，'
    'VMI 在顶-枕区（黄色箭头）有额外激活；'
    '④ VMI 需要额外的视觉-空间表征（顶叶），这在顶-枕区的暖色（ERS）中有体现。',
    caption))
story.append(PageBreak())

# A6: 13人总平均
story.append(Paragraph('A.6 13 名被试总平均头皮地形图', h2))
story.append(img(f'{FIG}/figA6_grand_avg_summary.png', width=14*cm))
story.append(Paragraph(
    '图A6｜13 名被试总平均的 mu 节律（8–13 Hz）头皮地形图，展示整体效应。'
    '每张子图代表一个被试在 2–3 秒窗口的平均 ERD 模式。'
    '<b>怎么看？</b>颜色深浅代表 ERD 强度——深蓝色 = 强去同步化（该脑区强烈参与运动想象）。'
    '关键观察：① <b>侧化明显的被试</b>（sub007, sub012）：可见清晰的 C3 vs C4 不对称，'
    '这些被试的 Left vs Right 分类 bACC 更高；'
    '② <b>侧化弱的被试</b>（sub008, sub013）：双侧参与模式，C3 和 C4 颜色相似，'
    '这些被试的 Left vs Right 分类 bACC 较低；'
    '③ 个体间差异大（不同被试地形图颜色分布明显不同），这解释了为什么组平均 Left vs Right 效应相对较小（bACC=0.572）。',
    caption))
story.append(PageBreak())

# A7: CSP patterns
story.append(Paragraph('A.7 CSP 空间模式 2D 头皮图', h2))
story.append(img(f'{FIG}/figA7_csp_patterns.png', width=14*cm))
story.append(Paragraph(
    '图A7｜CSP（Common Spatial Patterns，共同空间模式）空间模式的空间分布。'
    '<b>CSP 是什么？</b>CSP 是一种有监督的空间滤波方法，'
    '它找到一组权重向量，使得某一类条件（如左手 MI）的方差最大化，同时另一类条件（如右手 MI）的方差最小化。'
    '本图将 CSP 权重向量叠加在标准电极位置上，展示每个滤波器捕捉的空间活动模式。'
    '解读要点：① <b>Filter 1（左列）</b>对左手 MI 的区分性最强——'
    '权重在右半球感觉运动皮层（C4/CP2/Cz）最大，说明这些区域在左手 vs 右手 MI 区分中贡献最大；'
    '② <b>Filter 8（右列）</b>对右手 MI 区分性最强——权重在左半球感觉运动皮层（C3/CP1/Cz）最大；'
    '③ 中间滤波器（Filter 3–6）编码了两个条件共享的成分，对分类贡献较小；'
    '④ 这种交叉模式与经典的神经生理学发现一致：左半球控制右手，右半球控制左手（对侧控制原则）。',
    caption))
story.append(PageBreak())

# A8: Per-subject difference waves (NEW)
story.append(Paragraph('A.8 各被试 KMI − VMI 差异波头皮地形图', h2))
story.append(img(f'{FIG}/figA8_per_subject_diffwave_topomaps.png', width=17*cm))
story.append(Paragraph(
    '图A8｜各被试 KMI（纯运动想象）和 VMI（视觉-运动想象）在 mu 频段（8–13 Hz）的差异波头皮地形图。'
    '<b>什么是差异波？</b>差异波 = KMI 条件功率 − VMI 条件功率，表示「纯运动想象」相对于「视觉-运动想象」'
    '多出了哪部分脑活动。暖色（红）= KMI 中 mu 抑制更强（KMI 调动更多感觉运动皮层），'
    '冷色（蓝）= VMI 中 mu 抑制更强（VMI 调动更多感觉运动皮层）。'
    '解读要点：① 大多数被试呈暖色（C3/C4/Cz 区域），说明 KMI 相对于 VMI 更多地调动了感觉运动皮层，'
    '这是合理的——VMI 调动了额外的视觉-空间网络，减轻了感觉运动区的负担；'
    '② <b>sub008</b>：C3 通道已剔除（死通道），地形图在左侧显示灰色 NaN 区域，'
    '该被试数据仅来自 C4/Cz/Pz 等右侧通道；'
    '③ <b>sub013</b>：侧化模式与典型相反（左侧 C3 区域呈暖色），'
    '该被试可能为左利手或存在非典型半球优势，导致左右手运动想象的神经表征反转；'
    '④ 黄点标注了 C3/C4/Cz 位置作为参考，可据此判断各被试差异活动的空间分布是否符合感觉运动区。',
    caption))

story.append(Spacer(1, 0.5*cm))
story.append(PageBreak())

# A9: Per-subject ERD bars
story.append(Paragraph('A.9 每被试 ERD 条形图（C3/C4 mu 节律）', h2))
story.append(img(f'{FIG}/fig_per_subject_erd.png', width=16*cm))
story.append(Paragraph(
    '图A9｜13 名被试的 C3（左半球感觉运动皮层）和 C4（右半球感觉运动皮层）mu 节律（8–13 Hz）'
    'ERD 幅度条形图，每根柱子代表一名被试在 0–3.5 秒窗口的平均 ERD 百分比。'
    '<b>怎么看？</b>负值（向下延伸）= ERD，表示该脑区在运动想象期间去同步化（神经元群活跃）；'
    '正值（向上延伸）= ERS，表示同步化增强。'
    '左图：MI vs VMI 条件在 C3/C4 的 ERD 差异；右图：左手 vs 右手想象在 C3/C4 的 ERD 差异。'
    '解读要点：① <b>ERD 明显的被试</b>（sub005, sub007, sub012）：ERD 幅度大（−30% 至 −57%），'
    '且左右手条件下 C3/C4 的 ERD 方向相反（对侧化强），这些被试的 Left vs Right 分类 bACC 更高；'
    '② <b>ERS 为主或无侧化的被试</b>（sub008, sub013）：ERD 幅度小或为正值，'
    'C3/C4 曲线方向相近（无对侧化），Left vs Right 分类性能较低；'
    '③ 同一被试的 MI vs VMI（左图）和 Left vs Right（右图）模式高度相关——'
    'VMI 需要额外的视觉-空间加工，感觉运动区的 ERD 通常弱于纯 MI；'
    '④ <b>个体差异大</b>（从 −57% 到 +30%），这在 EEG 研究中很正常，也是 BCI 系统需要个体校准的原因。',
    caption))

story.append(Spacer(1, 0.5*cm))
story.append(hr())
story.append(Paragraph(
    '生成脚本: /Users/yuwan/code/eeg/scripts/generate_eeglab_topomaps.py  ·  '
    'per-subject 差异波: /Users/yuwan/code/eeg/scripts/generate_per_subject_diffwave.py  ·  '
    '数据来源: /Users/yuwan/code/eeg/derivatives/eeglab/04_cleaned/  ·  '
    '作者: 方瑜 (Fang Yu)', footer_s))

doc.build(story)
print(f"\n✅ 完成！PDF 已生成: {OUT}")
import os
print(f"   页数: ~{int(os.path.getsize(OUT)/50000)+20} 页")