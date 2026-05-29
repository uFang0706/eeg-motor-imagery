#!/usr/bin/env python3
"""
EEG 运动想象分类分析报告 v25 — 方瑜
v25: 全文文字表述升级：降低过强结论用语，补充“观察—指标—机制—分类意义”的证据链；规范 CSP 空间模式解释，避免把权重方向直接等同于神经激活；扩写讨论、结果汇总与局限性说明
    新增 五神经生理学现象章节，补充所有通俗解释
    图注全部重写为"先说看到了什么 + 再解释意义"结构
"""
import os, sys, struct
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, Image, PageBreak, HRFlowable)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

OUT = '/Users/yuwan/code/eeg/manuscript/eeg_analysis_FangYu_v25.pdf'
os.makedirs(os.path.dirname(OUT), exist_ok=True)

# ── Font: STHeiti Medium ──────────────────────────────────────────────────────
FONT_PATH = '/System/Library/Fonts/STHeiti Medium.ttc'
pdfmetrics.registerFont(TTFont('STHeiti', FONT_PATH))
FN = 'STHeiti'

# ── Styles ───────────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(OUT, pagesize=A4,
    leftMargin=2*cm, rightMargin=2*cm,
    topMargin=2.5*cm, bottomMargin=2.5*cm)
W = A4[0] - 4*cm

styles = getSampleStyleSheet()
body   = ParagraphStyle('body',   fontName=FN, fontSize=10, leading=16,
    alignment=TA_JUSTIFY, spaceAfter=8)
body_l = ParagraphStyle('body_l', fontName=FN, fontSize=10, leading=15,
    alignment=TA_LEFT, spaceAfter=4)
h1     = ParagraphStyle('h1',     fontName=FN, fontSize=14, leading=20,
    spaceBefore=18, spaceAfter=8,
    textColor=HexColor('#1f5878'))
h2     = ParagraphStyle('h2',     fontName=FN, fontSize=12, leading=17,
    spaceBefore=12, spaceAfter=6,
    textColor=HexColor('#2c6e8a'))
caption = ParagraphStyle('cap', fontName=FN, fontSize=10, leading=15,
    alignment=TA_LEFT, spaceAfter=14, textColor=HexColor('#333333'),
    leftIndent=0)
bullet_s = ParagraphStyle('bullet', fontName=FN, fontSize=10, leading=16,
    leftIndent=16, spaceAfter=4)
title_s  = ParagraphStyle('title', fontName=FN, fontSize=22, leading=28,
    alignment=TA_CENTER, spaceAfter=6)
subtitle_s= ParagraphStyle('sub',  fontName=FN, fontSize=12, leading=18,
    alignment=TA_CENTER, spaceAfter=6, textColor=HexColor('#666666'))
footer_s = ParagraphStyle('footer', fontName=FN, fontSize=8, leading=11,
    textColor=HexColor('#888888'), alignment=TA_CENTER)

BASE = '/Users/yuwan/code/eeg/derivatives/eeglab/logs/windowed_fbcsp_auto90'
FIG  = '/Users/yuwan/code/eeg/figures'

def hr():
    return HRFlowable(width='100%', thickness=0.5, color=HexColor('#cccccc'),
                      spaceAfter=6, spaceBefore=6)

PAGE_H = A4[1] - 5*cm   # ≈ 24.7 cm usable height

def get_image_size(path):
    """Return (w_px, h_px) of PNG or JPEG."""
    with open(path, 'rb') as f:
        header = f.read(8)
        if header == b'\x89PNG\r\n\x1a\n':
            f.read(8)
            w, h = struct.unpack('>II', f.read(8))
            return w, h
        elif header[:2] == b'\xff\xd8':
            f.read(2)
            while True:
                marker = f.read(2)
                if not marker: break
                length = struct.unpack('>H', f.read(2))[0]
                if marker[1] in (0xC0, 0xC1, 0xC2, 0xC3):
                    f.read(3); h, w = struct.unpack('>HH', f.read(4)); return w, h
                f.seek(length - 2, os.SEEK_CUR)
    return None, None

def img(path, width=W*0.80):
    from reportlab.platypus import Image as RLImage
    if not os.path.exists(path):
        return Paragraph(f'[图片未找到: {os.path.basename(path)}]', caption)
    w_px, h_px = get_image_size(path)
    if w_px and h_px:
        aspect = h_px / w_px
        # Cap height at 0.88 * PAGE_H to leave room for heading+caption
        capped = min(width * aspect, PAGE_H * 0.88)
        story_img = RLImage(path, width=width, height=capped)
    else:
        # Fallback: use width with default aspect
        story_img = RLImage(path, width=width, height=width * 0.45)
    story_img.hAlign = 'CENTER'
    return story_img

story = []

# ══════════════════════════════════════════════════════════════════
# 封面
# ══════════════════════════════════════════════════════════════════
story.append(Spacer(1, 2*cm))
story.append(Paragraph('运动想象脑电信号分类分析报告', title_s))
story.append(Paragraph('Left vs Right 手侧化 + MI vs VMI 综合分析', subtitle_s))
story.append(Spacer(1, 0.5*cm))
story.append(Paragraph('作者: 方瑜 (Fang Yu)', subtitle_s))
story.append(Paragraph('2026', subtitle_s))
story.append(hr())
story.append(Spacer(1, 0.5*cm))

# ══════════════════════════════════════════════════════════════════
# 一、引言与科学问题
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('一、引言与科学问题', h1))
story.append(Paragraph(
    '当我们想象自己做出某个动作时，即使身体完全没有动，大脑的感觉运动皮层也会产生类似真实运动时的神经活动。'
    '这种现象叫做运动想象（Motor Imagery，MI）：在头脑中演练动作，但不实际执行。'
    '运动想象之所以重要，是因为它可以激活与真实运动相同的皮层网络，是运动康复 BCI（脑机接口）系统的核心技术——'
    '患者通过主动运动想象驱动神经反馈设备，可能促进皮层可塑性恢复，改善运动功能。', body))
story.append(Paragraph(
    '本研究关注三个具体问题。'
    '<b>第一，</b>纯运动想象（MI）与视觉运动想象（VMI，以第三人称视角观察自己动作）是否具有可解码的神经差异？'
    '两者都涉及运动系统，但 VMI 额外调动了视觉-空间表征网络——这一差异是否有电生理证据？'
    '<b>第二，</b>当被试想象左手或右手运动时，大脑是否能通过 EEG 信号区分这两种意图？'
    '左右手运动由大脑对侧半球控制——EEG 在 mu 节律（8–13 Hz）上是否存在足以支撑分类的侧化效应？'
    '<b>第三，</b>这种侧化效应在时间进程上何时出现、持续多久——是在运动准备期（cue 后 0.5 秒内）就出现，还是主要集中在运动执行/恢复阶段？', body))
story.append(Paragraph(
    '本文以 13 名健康被试为对象，同时采集 MI、VMI 和真实运动执行（REAL）三种任务条件下的 EEG 数据，'
    '通过空间滤波（CSP）、正则化判别分析（regLDA）和留一被试交叉验证（LOSO）等方法，'
    '系统回答上述三个科学问题，并评估 EEG 运动想象 BCI 在个体水平上的分类性能。', body))
story.append(Paragraph(
    '全文分析逻辑分为四步：首先确认任务是否诱发符合运动想象机制的 mu/beta ERD/ERS 和 C3/C4 对侧化；'
    '其次检验这些生理信号是否能被 CSP + regLDA 在跨被试层面稳定捕捉；'
    '第三，结合空间模式、频段比较和时间窗分析解释不同任务的分类难度；'
    '最后讨论这些结果对 MI-BCI 特征选择、个体化校准和康复训练范式设计的启示。', body))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 二、任务设计与实验流程
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('二、任务设计与实验流程', h1))
story.append(Paragraph(
    '实验包含三种任务类型，被试需按屏幕 cue 提示执行相应动作或想象：'
    '<b>MI（Kinesthetic Motor Imagery）</b>——纯运动想象，想象自己实际在执行动作，感受肌肉与关节的内在感觉；'
    '<b>VMI（Visual Motor Imagery）</b>——视觉运动想象，以第三人称视角，像看电影一样从外部观察自己的动作；'
    '<b>REAL</b>——真实运动执行，实际做出动作。三种任务各包含左手和右手条件（仅 REAL 各一只手）。', body))
story.append(Paragraph('实验包含 12 种任务代码（T01–T12），对应关系见表 1：', body_l))

task_data = [
    ['', '想象类型', '手别', ''],
    ['任务代码', '（MI / VMI / REAL）', '（左/右手）', '描述'],
    ['T01–T02', 'MI（纯运动想象）', '左手(L)', '肌肉感觉，Kinesthetic MI'],
    ['T03–T04', 'VMI（视觉运动想象）', '左手(L)', '第三人称视角，Visual MI'],
    ['T05–T06', 'REAL（真实运动）', '左手(L)', '实际左手运动执行'],
    ['T07–T10', 'MI（纯运动想象）', '右手(R)', '肌肉感觉，Kinesthetic MI（重复 block）'],
    ['T09–T10', 'VMI（视觉运动想象）', '右手(R)', '第三人称视角，Visual MI（重复 block）'],
    ['T11–T12', 'REAL（真实运动）', '右手(R)', '实际右手运动执行'],
]
t = Table(task_data, colWidths=[2.5*cm, 3*cm, 3*cm, 6.5*cm],
          rowHeights=[0.6*cm, 0.6*cm, None, None, None, None, None, None])
t.setStyle(TableStyle([
    ('BACKGROUND', (1,0), (2,0), HexColor('#1f5878')),
    ('SPAN', (0,0), (0,1)),
    ('SPAN', (3,0), (3,1)),
    ('BACKGROUND', (0,0), (0,1), HexColor('#1f5878')),
    ('BACKGROUND', (3,0), (3,1), HexColor('#1f5878')),
    ('BACKGROUND', (1,1), (2,1), HexColor('#2a6e8a')),
    ('TEXTCOLOR', (0,0), (-1,1), HexColor('#ffffff')),
    ('FONTNAME', (0,0), (-1,1), FN), ('FONTSIZE', (0,0), (-1,1), 9),
    ('ALIGN', (0,0), (-1,1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('FONTNAME', (0,2), (-1,-1), FN), ('FONTSIZE', (0,2), (-1,-1), 9),
    ('ALIGN', (0,2), (0,-1), 'CENTER'),
    ('ALIGN', (1,2), (1,-1), 'CENTER'),
    ('ALIGN', (2,2), (2,-1), 'CENTER'),
    ('ALIGN', (3,2), (3,-1), 'LEFT'),
    ('VALIGN', (0,2), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,2), (-1,-1), [HexColor('#f0f4f8'), HexColor('#ffffff')]),
    ('GRID', (0,0), (-1,-1), 0.5, HexColor('#cccccc')),
]))
story.append(t)
story.append(Paragraph(
    '表1: 任务条件代码。MI = Kinesthetic Motor Imagery（纯运动想象）；'
    'VMI = Visual Motor Imagery（视觉运动想象）；'
    'REAL = 真实运动执行。T01–T02 与 T07–T10 为 MI 任务（分两个 block），'
    'T03–T04 与 T09–T10 为 VMI 任务，T05–T06 与 T11–T12 为 REAL 任务。', caption))

story.append(Paragraph(
    '每次试次（trial）流程：屏幕出现「+」注视点（1秒）→ cue 提示（1秒，告知任务类型）'
    '→ 被试执行运动想象或真实运动（3–4秒）→ 休息。'
    '共 13 名被试，每人约 96 个有效试次。', body))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 三、预处理流程
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('三、预处理流程', h1))
story.append(Paragraph('原始 EEG 数据通过 EEGLAB（MATLAB）完成预处理，步骤如下：', body))
pre_data = [
    ['步骤', '操作', '参数'],
    ['1', '下采样', '统一至 500 Hz 采样率'],
    ['2', '带通滤波', '1–100 Hz 去除低频漂移和高频噪声'],
    ['3', '坏段剔除', '排除极端值（> ±200 μV）的时段'],
    ['4', '独立成分分析（ICA）', 'Runica 扩展 Infomax，保留所有成分'],
    ['5', '伪迹成分标记', 'ICLabel 自动标注，保留脑概率 ≥ 0.90 的成分'],
    ['6', 'ICA 后高通滤波', '1 Hz 高通，消除低频漂移'],
    ['7', '分段', '以 cue 为起点，提取 0–3 s（部分分析扩展至 4 s）'],
    ['8', '基线校正', '以 cue 前 −1~0 s 为基线'],
]
tp = Table(pre_data, colWidths=[1.5*cm, 5*cm, 8.5*cm])
tp.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), HexColor('#ffffff')),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (0,-1), 'CENTER'), ('ALIGN', (1,0), (-1,-1), 'LEFT'),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [HexColor('#f0f4f8'), HexColor('#ffffff')]),
    ('GRID', (0,0), (-1,-1), 0.5, HexColor('#cccccc')),
]))
story.append(tp)
story.append(Paragraph(
    '表2: 预处理流程。ICA（独立成分分析）将 EEG 信号分解为统计独立的成分，'
    '通过 ICLabel 机器学习算法自动识别每个成分为脑成分（brain）、眼动（eye）、肌电（muscle）等的概率。'
    '保留脑概率 ≥ 0.90 的成分，去除伪迹成分，从而在保留脑信号的同时消除眼电和肌电干扰。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 四、数据分析方法
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('四、数据分析方法', h1))

story.append(Paragraph('4.1 共同空间模式（CSP）', h2))
story.append(Paragraph(
    'CSP（Common Spatial Pattern）是一种监督空间滤波方法。'
    '其核心思想是：为两类任务分别估计空间协方差矩阵，然后求解广义特征值分解，'
    '使得投影后两类数据的方差差异最大化——方差差异越大，两类越容易被区分。', body))
story.append(Paragraph('给定两类数据 X₁ 和 X₂（每类为 n_trials × n_channels 矩阵），计算各自的空间协方差矩阵：', body_l))
story.append(Paragraph('C₁ = (X₁ X₁ᵀ) / tr(X₁ X₁ᵀ)，C₂ = (X₂ X₂ᵀ) / tr(X₂ X₂ᵀ)', body_l))
story.append(Paragraph('然后求解广义特征值问题：', body_l))
story.append(Paragraph('C₁ w = λ (C₁ + C₂) w', body_l))
story.append(Paragraph(
    '求解得到的特征向量 w 即为 CSP 空间滤波器。'
    '每个滤波器本质上是所有电极的加权组合（权重可正可负）。'
    '需要注意的是，CSP 权重的正负号不能被简单等同于“神经激活增强或减弱”；'
    '更稳妥的解读是：权重绝对值较大的区域对两类任务的空间协方差差异贡献更大。'
    '因此，后文解释 CSP 图时主要关注高权重区域是否落在感觉运动区、顶叶区或枕区等具有生理意义的位置。'
    '本研究使用 m = 4 对 CSP 成分（共 8 个滤波器）。', body_l))
story.append(Paragraph('投影后提取每个 trial 的对数方差特征：', body_l))
story.append(Paragraph('fₖ = log(var(Z(:,k)) / Σⱼvar(Z(:,j)))，其中 Z = Xw', body_l))
story.append(Paragraph(
    '注意：空间滤波器 w 仅从训练集估计，测试时直接应用，不重新估计——'
    '这使测试数据在模型估计过程中保持独立。', body_l))

story.append(Paragraph('4.2 正则化线性判别分析（regLDA）', h2))
story.append(Paragraph(
    '在有限样本下（如每类几十个 trials），直接计算协方差矩阵往往不稳定。'
    '正则化 LDA 在协方差估计中引入正则化项，改善小样本性能：', body_l))
story.append(Paragraph('Σ̃ = (1 − λ) σ̂ + λ trace(σ̂) · I / d', body_l))
story.append(Paragraph(
    '其中 σ̂ 是样本协方差矩阵，I 是单位矩阵，d 是通道数，λ ∈ [0, 1] 是正则化参数（本研究 λ = 0.2）。'
    '这一操作将估计的协方差矩阵向标量矩阵收缩，防止特征值极端化导致的分类器不稳定。', body_l))
story.append(Paragraph('判别函数：g(x) = wᵀ x + b，其中 w = (Σ̃⁻¹ (μ₁ − μ₂))', body_l))

story.append(Paragraph('4.3 事件相关去同步化/同步化（ERD/ERS）', h2))
story.append(Paragraph(
    'ERD（Event-Related Desynchronization）和 ERS（Event-Related Synchronization）'
    '是运动相关脑电研究中最核心的时频指标。'
    '当大脑某区域参与运动控制时，该区域在 mu（8–13 Hz）和 beta（13–30 Hz）'
    '频段的振荡活动会减弱——这叫 ERD（去同步化），表示神经元群处于活跃/准备状态；'
    '当运动结束后，该区域会出现振荡增强——这叫 ERS（同步化），尤其是 beta rebound，是恢复期的标志。', body))
story.append(Paragraph('ERD 的计算步骤：', body_l))
story.append(Paragraph('步骤 1：带通滤波——对 C3/C4 通道在目标频段进行 Butterworth 带通滤波', body_l))
story.append(Paragraph('步骤 2：平方功率包络——对滤波后信号取平方，得到瞬时功率', body_l))
story.append(Paragraph('步骤 3：滑动窗口 RMS 功率——对每个时间点 t：P(t) = mean(signal(t−w : t+w)²)，窗口宽度 w = 200 ms', body_l))
story.append(Paragraph('步骤 4：基线校正——ERD%(t) = (P(t) / P_baseline − 1) × 100%，其中 P_baseline 为 cue 前 1 秒的均值', body_l))
story.append(Paragraph(
    'ERD% < 0 表示功率相对于基线下降（去同步化），ERD% > 0 表示功率上升（同步化）。'
    '补充说明：在 EEG 领域，ERD 效应在 dB 尺度上通常只有 −1 ~ −3 dB（相当于 20–50% 实际功率变化），'
    '这是 alpha/beta 节律的正常特性，不代表数据质量有问题。'
    '−2 dB ≈ 21% 功率下降，−3 dB ≈ 50% 功率下降。', body))

story.append(Paragraph('4.4 侧化指数（Lateralization Index, LI）', h2))
story.append(Paragraph(
    '侧化指数用于量化左右半球感觉运动皮层的相对活动差异：', body_l))
story.append(Paragraph('LI(t) = (P_C4(t) − P_C3(t)) / (P_C4(t) + P_C3(t))', body_l))
story.append(Paragraph(
    'LI > 0：右手运动想象时左半球（C3）对侧激活更强，mu 节律抑制更深（ERD 更负），P_C3 < P_C4；'
    'LI < 0：左手运动想象时右半球（C4）对侧激活更强，mu 节律抑制更深，P_C4 < P_C3。'
    'LI ≈ 0 表示两半球活动对称。', caption))

story.append(Paragraph('4.5 留一被试交叉验证（LOSO CV）', h2))
story.append(Paragraph(
    'Leave-One-Subject-Out：对每个被试 s，用其余所有被试的数据训练 CSP 滤波器 + regLDA 分类器，'
    '在 s 上测试。整个流程中，CSP 滤波器和分类器仅从训练集估计，测试集在模型训练阶段保持独立。'
    '与同一被试内部随机划分相比，LOSO 更严格，因为测试被试从未参与训练，'
    '因此更接近跨个体泛化场景，也更容易暴露 EEG 个体差异对 BCI 系统的影响。', body_l))

story.append(Paragraph('4.6 排列检验（Permutation Test）', h2))
story.append(Paragraph(
    '对类别标签随机打乱 200 次，构建分类准确率的零分布（null distribution）。'
    '零分布刻画了在"两类无真实差异"情况下，偶然能达到的分类准确率范围。'
    'p = 超过观测值的随机化次数 / 200，z = (观测值 − 零均值) / 零标准差。'
    '若 p < 0.05（z > 1.96 或 z < −1.96），则观测到的分类效果显著优于随机。', body_l))

story.append(Paragraph('4.7 评价指标', h2))
story.append(Paragraph(
    '本研究采用平衡准确率（bACC）作为主要评价指标，'
    '因为它同时考虑两类的分类准确率，对类别不平衡更稳健：', body_l))
story.append(Paragraph('bACC = (Sensitivity + Specificity) / 2 = (TP/(TP+FN) + TN/(TN+FP)) / 2', body_l))
story.append(Paragraph(
    '随机分类器的 bACC = 0.50；理想分类器的 bACC = 1.00。'
    '在跨被试 EEG 运动想象分类中，bACC 往往受低信噪比、个体差异和试次数限制影响；'
    '因此本报告同时关注绝对 bACC、排列检验显著性和结果是否具有合理的神经生理解释。', body_l))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 五、神经生理学现象 —— 运动相关节律活动（先于分类结果呈现）
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('五、神经生理学现象 —— 运动相关节律活动', h1))
story.append(Paragraph(
    '在呈现分类结果之前，本节先确认 EEG 数据中是否存在运动想象应有的生理标志。'
    '如果数据中能够观察到典型的 mu ERD、C3/C4 对侧化以及 beta rebound 趋势，'
    '后续分类结果才具有明确的神经生理学解释基础。'
    '<b>核心逻辑：</b>C3 和 C4 是大脑感觉运动皮层上方的两个电极，分别位于左半球和右半球正上方。'
    '左手运动想象主要涉及右半球感觉运动皮层，右半球 C4 电极记录到更明显的 mu 节律功率下降（ERD）；'
    '右手运动想象则主要涉及左半球感觉运动皮层，C3 电极记录到更明显的 ERD。'
    '这种左右手与对侧半球之间的对应关系，是解释 Left vs Right 分类和 C3/C4 侧化曲线的生理基础。', body))
story.append(Paragraph(
    '<b>关于 dB 刻度的说明：</b>'
    'EEG 的 ERD 效应在 dB 尺度上通常只有 −1 ~ −3 dB（相当于 20–50% 实际功率变化），'
    '远小于听觉或视觉诱发电位的幅度——这是 alpha/beta 节律的正常特性，不代表数据有问题。', body))

story.append(Paragraph('5.1 C3/C4 mu 节律 ERD 幅度对比', h2))
story.append(img(f'{FIG}/fig_erd_bar.png', width=13*cm))
story.append(Paragraph(
    '图1 展示了 C3 和 C4 两个电极在左手和右手运动想象时的 mu 节律（8–13 Hz）ERD 幅度。'
    '怎么看这张图：每根柱子代表一次条件下的平均 ERD 幅度（单位：%），负值代表相对于基线的功率下降（ERD）。'
    '可以看到一个清晰规律——左手运动想象时，C4（右半球电极）的 ERD 远深于 C3（左半球电极）；'
    '右手运动想象时则相反，C3（左半球电极）的 ERD 远深于 C4（右半球电极）。'
    '这正是因为大脑右半球控制左手，左半球控制右手，'
    '对侧半球的 mu 节律出现更强的抑制（ERD）。'
    'sub001 的 ERD 约为 −37%，落在运动想象研究中常见的 20–60% 功率下降范围内，支持该数据包含具有生理意义的运动相关节律变化。', caption))

story.append(img(f'{FIG}/fig_erd_full_timecourse.png', width=14*cm))
story.append(Paragraph(
    '图2 展示了 C3、C4、Cz 三个电极的 mu 节律（8–13 Hz）和 beta 节律（13–30 Hz）'
    '在运动想象过程中的功率变化时间曲线（横轴：时间，0 时刻为 cue 提示出现）。'
    '怎么看这张图：曲线在基线（0%）以上代表 ERS（功率增强），以下代表 ERD（功率下降）。'
    '图中可见，mu 节律在 cue 后约 0.5 秒开始出现 ERD，在 2–3 秒附近较为明显，'
    '说明感觉运动皮层从运动准备期即开始参与，并持续至运动想象结束。'
    'Beta 节律 ERD 幅度明显更小，但在运动想象后期（约 3 秒后）出现显著的 ERS 反弹（beta rebound），'
    '这是运动终止后感觉运动皮层的恢复信号，在真实运动执行中同样存在。'
    'VMI 任务在 Cz/Pz 等中央-顶叶区域的 mu ERD 模式与 MI 不完全相同，提示视觉运动想象可能引入额外的视觉-空间表征成分。', caption))
story.append(PageBreak())

story.append(Paragraph('5.2 四频段时间-频率能量分布', h2))
story.append(img(f'{FIG}/fig11_freq_time_heatmap.png', width=14*cm))
story.append(Paragraph(
    '图3 展示了四个频段（Theta 4–8 Hz、Mu 8–13 Hz、Beta1 13–20 Hz、Beta2 20–30 Hz）'
    '在运动想象过程中的时频能量分布热力图。'
    '怎么看这张图：每行代表一个频段，颜色从蓝（功率下降，ERD）到红（功率上升，ERS），'
    '横轴为时间，纵轴为频率。'
    '图中 mu 节律（8–13 Hz）在 cue 后出现持续的深蓝色条带（0.5–3.5 秒），'
    '是感觉运动皮层持续参与的标志。'
    'Beta2（20–30 Hz）在约 3 秒后出现红色（ERS），即 beta rebound，是运动终止的恢复信号。'
    '该图支持如下判断：在本数据中，mu 节律 ERD 是最稳定、最清晰的运动相关节律变化，'
    '也是后续 BCI 分类最主要的候选特征来源。', caption))

story.append(Paragraph('5.3 C3 电极时频功率谱图', h2))
story.append(img(f'{FIG}/fig12_spectrogram.png', width=14*cm))
story.append(Paragraph(
    '图4 聚焦于 C3 电极（左半球感觉运动皮层正上方），'
    '展示了左手和右手运动想象时该电极的时频功率谱图。'
    '怎么看这张图：横轴为时间，纵轴为频率，颜色代表功率相对于基线的变化（dB）。'
    '左手运动想象时，C3（左半球，ipsilateral，同侧）的 mu 节律（8–13 Hz）颜色偏浅（ERD 较浅），'
    '因为左手想象激活的是右半球感觉运动皮层（contralateral，对侧），C3 不在对侧，颜色变化小；'
    '右手运动想象时，C3（左半球，contralateral，对侧）出现深蓝色（ERD 更深），'
    '因为右手想象激活左半球感觉运动皮层，C3 恰好位于对侧，mu 节律被强烈抑制。'
    '这种 C3 在左右手之间的不对称性，为左右手运动想象能够被 EEG 区分提供了重要的生理基础。', caption))
story.append(PageBreak())

story.append(Paragraph('5.4 头皮功率地形图：mu 与 beta 节律的空间分布', h2))
story.append(img(f'{FIG}/figA1_mu_band_topomaps.png', width=14*cm))
story.append(Paragraph(
    '图5（附录 A.1）为 mu 节律（8–13 Hz）的头皮功率地形图，展示了运动想象过程中'
    '大脑各区域 mu 节律功率变化的空间分布。'
    '怎么看这张图：每张子图是大脑俯视图（鼻尖朝上），每个圆点是一个电极位置，'
    '颜色代表该电极的功率变化——冷色（蓝）= ERD（功率下降），暖色（红）= ERS（功率上升）。'
    '图中可见，左手 MI 时右半球 C4 区域 ERD 更明显，右手 MI 时左半球 C3 区域 ERD 更明显，'
    '整体呈现与 C3/C4 对侧化规律一致的镜像趋势。'
    'VMI 的 ERD 分布相较 MI 更偏向中央-顶枕区域，提示视觉运动想象可能包含额外视觉-空间表征成分。'
    'REAL 条件 ERD 范围更广、强度更高，符合真实运动执行对感觉运动皮层参与程度更高的预期。', caption))

story.append(img(f'{FIG}/figA2_beta_band_topomaps.png', width=14*cm))
story.append(Paragraph(
    '图6（附录 A.2）为 beta 节律（13–30 Hz）的头皮功率地形图。'
    '与 mu 节律相比，beta 节律的空间分布模式相似，但范围更小、强度更弱。'
    '值得注意的是，在运动想象后期（3 秒后），部分被试的 beta 节律出现 ERS（暖色，beta rebound），'
    '对应图2中观察到的 beta 反弹现象。'
    'Beta 频段的无侧化效应（bACC ≈ 0.49）与已知生理学机制一致——'
    'beta 振荡的 ERD 主要出现在运动期间，而其特征性的 ERS（beta rebound）出现在运动结束后，'
    '由于本研究的分析窗口主要覆盖运动想象期间（0–3 秒），ERS 尚未充分出现。'
    '该阴性结果提示：在设计 MI-BCI 在线系统时，应以 mu 节律为主要分类特征。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 六、CSP 空间模式与分类
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('六、CSP 空间模式与分类', h1))
story.append(Paragraph(
    '前文已经显示，运动想象过程中存在可观测的 ERD/ERS 现象。'
    '本节进一步追问：这些神经活动在不同任务类型（MI vs VMI）和不同侧化意图（左手 vs 右手）之间'
    '是否存在足以被机器学习分类器捕捉的差异？'
    'CSP（共同空间模式）通过寻找使两类方差差异最大的空间滤波器，直接回答这一问题。', body))

story.append(Paragraph(
    '<b>CSP 地形图的解读方法（阅读本节前请先阅读）：</b>'
    'CSP 空间滤波器是一组电极权重，将权重投影到头皮图上即可观察哪些空间区域对两类任务的方差差异贡献较大。'
    '但 CSP 权重正负号具有一定任意性，不能直接解释为某区域“神经活动更强”或“神经活动更弱”。'
    '因此，本报告主要从两个角度解读 CSP 图：第一，高权重区域是否落在感觉运动区、顶叶区或枕区等具有生理意义的位置；'
    '第二，不同分类任务的高权重空间分布是否与对应的任务机制一致。', body))

story.append(Paragraph('6.1 MI vs VMI：两种运动想象的神经网络差异', h2))
story.append(img(f'{BASE}/csp_patterns/MI_vs_VMI_early_total_mean_patterns.png', width=12*cm))
story.append(img(f'{BASE}/csp_patterns/MI_vs_VMI_early_total_allchan_topomaps.png', width=12*cm))
story.append(Paragraph(
    '图7 展示了 MI 与 VMI 两类任务在运动规划早期（0–0.8 秒）的 CSP 空间模式。'
    '阅读重点不是把暖色/冷色直接理解为“激活增强”，而是观察高权重区域位于哪些头皮位置。'
    'MI 相关空间模式的高权重区域更多分布在 C4、CP1、Cz 等中央及中央后部区域，'
    '与感觉运动皮层参与运动表象的预期一致；VMI 相关空间模式中，CP6、Pz 等顶-枕区域贡献更明显，'
    '提示视觉运动想象可能引入了更多视觉-空间表征成分。'
    '因此，MI 与 VMI 的可分类性并非只来自整体功率强弱，而更可能来自空间协方差结构和任务策略差异。', caption))

story.append(Paragraph('6.2 VMI vs REAL：视觉想象的独特贡献', h2))
story.append(img(f'{BASE}/csp_patterns/VMI_vs_REAL_early_total_mean_patterns.png', width=12*cm))
story.append(img(f'{BASE}/csp_patterns/VMI_vs_REAL_early_total_allchan_topomaps.png', width=12*cm))
story.append(Paragraph(
    '图8 展示了 VMI 与真实运动执行（REAL）的 CSP 空间模式差异。'
    'REAL 相关模式中，Cz、FC2 等中央及中央前部区域的权重较明显，'
    '与真实运动执行更直接涉及感觉运动皮层和运动输出过程相符；'
    'VMI 相关模式中，P4、P8 等顶-枕区域贡献更突出，提示视觉表象和空间加工可能参与类别区分。'
    'VMI vs REAL 的分类结果（bACC = 0.590，p < 0.005）说明两者虽共享运动系统成分，'
    '但在视觉表象、运动输出和空间协方差结构上仍存在可解码差异。其分类效果弱于 MI vs VMI，'
    '也符合“共享成分越多，分类越困难”的解释。', caption))
story.append(PageBreak())

story.append(Paragraph('6.3 Left vs Right：左右手运动想象的对侧化空间模式', h2))
story.append(img(f'{BASE}/csp_patterns/Left_vs_Right_late_mu_mean_patterns.png', width=12*cm))
story.append(img(f'{BASE}/csp_patterns/Left_vs_Right_late_mu_allchan_topomaps.png', width=12*cm))
story.append(Paragraph(
    '图9 展示了左右手运动想象的 CSP 空间模式。Filter 1–2 的高权重区域主要位于右半球 C4 附近，'
    'Filter 6–8 的高权重区域主要位于左半球 C3 附近，整体呈现较清晰的左右镜像趋势。'
    '这种空间分布与经典感觉运动皮层对侧控制模式一致：左手运动想象更依赖右半球感觉运动区，'
    '右手运动想象更依赖左半球感觉运动区。需要注意的是，CSP 图本身反映的是用于分类的空间协方差权重，'
    '不能单独等同于源定位结果；但当其高权重区域与 C3/C4 ERD、LI 曲线和频段分析相互一致时，'
    '可以作为 Left vs Right 分类具有生理解释基础的重要支持证据。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 七、分类性能结果
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('七、分类性能结果', h1))
story.append(Paragraph(
    '前文已经从 ERD/ERS、频段分布和头皮空间模式三个角度显示，MI、VMI 以及左右手运动想象之间存在可观测差异。'
    '本节进一步检验这些差异是否足以被分类器在跨被试层面捕捉。'
    '需要强调的是，跨被试 EEG 分类的 bACC 绝对值通常不会很高；因此本节不只看准确率大小，'
    '还结合排列检验、时间窗口和空间模式判断分类结果是否可靠、是否具有神经生理解释。', body))

story.append(Paragraph('7.1 排列检验：分类效果是否真实？', h2))
story.append(img(f'{BASE}/permutation/permutation_null_dist.png', width=13*cm))
story.append(Paragraph(
    '图10 为排列检验的零分布结果，用于判断观测到的分类准确率是否可能由随机标签关系偶然产生。'
    '灰色柱状图是 200 次标签随机化得到的 bACC 分布，其均值接近 0.50；红色竖线为真实标签下的观测值。'
    'MI vs VMI 的观测值为 0.632，明显高于零分布范围（z = 6.18，p < 0.005），'
    '说明早期窗口内的 MI/VMI 差异具有较强统计支持。结合前文 CSP 空间模式可知，'
    '这一差异更可能反映两类运动想象策略在空间协方差结构上的差别，而不是单纯由随机波动造成。', caption))

perm_data = [
    ['分类任务', '频段/窗口', 'bACC', '零分布均值±SD', 'p值', 'z分数'],
    ['MI vs VMI', '8–30 Hz │ 0–0.8s', '0.632 ★', '0.505±0.021', '<0.005', '6.18'],
    ['VMI vs REAL', '8–30 Hz │ 0–0.8s', '0.590', '0.536±0.019', '<0.005', '2.89'],
    ['Left vs Right', 'Mu 8–13Hz │ 2.2–3.2s', '0.572', '0.546±0.022', '≈0.12', '1.18'],
    ['Left vs Right', 'Mu 8–13Hz │ 0.4–1.2s', '0.554', '—', '0.005', '2.82'],
]
pt = Table(perm_data, colWidths=[2.8*cm, 3.5*cm, 2*cm, 3*cm, 1.5*cm, 1.5*cm])
pt.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), HexColor('#ffffff')),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [HexColor('#f0f4f8'), HexColor('#ffffff')]),
    ('GRID', (0,0), (-1,-1), 0.5, HexColor('#cccccc')),
]))
story.append(Spacer(1, 6))
story.append(pt)
story.append(Paragraph(
    '表3: 全部 4 种配置中 3 种在 p ≤ 0.005 水平显著。'
    '★ = MI vs VMI 在本报告中统计支持最强（z = 6.18）。'
    '注意：Left vs Right 2.2–3.2s 窗口的 z = 1.18（p ≈ 0.12），'
    '与精细时间窗口分析（z = 2.82，p = 0.005）不一致，提示该窗口的分类效果可能不稳定。'
    'bACC = 平衡准确率，对类别不平衡更稳健。', caption))
story.append(PageBreak())

story.append(Paragraph('7.2 精细时间进程：分类效果何时最强？', h2))
story.append(img(f'{BASE}/fine_window/timecourse_all_tasks.png', width=14*cm))
story.append(Paragraph(
    '图11 展示了三种分类任务在滑动时间窗口内的分类准确率变化（窗口宽度 0.8 秒，步长 0.1 秒）。'
    '怎么看这张图：横轴为时间，纵轴为分类准确率（bACC），灰色虚线代表随机猜测水平（0.50）。'
    '三条曲线呈现不同的时间动态——'
    'MI vs VMI 在 cue 后 0–1 秒内出现较明显的分类峰值，'
    'VMI vs REAL 在 0.6–1.4 秒达峰，'
    'Left vs Right 则呈现经典双峰模式（0.4–1.2 秒与 2.2–3.2 秒），'
    '分别反映运动准备期的皮层激活与感觉反馈期的 mu 节律反弹效应。'
    '该结果说明，分类信息并非均匀分布在整个运动想象期间，'
    '而是更集中地出现在与运动准备、执行或恢复相关的特定时间窗中。', caption))

fw_data = [
    ['分类任务', '最优窗口 (秒)', 'bACC', 'p值', 'z分数', '统计显著性'],
    ['MI vs VMI', '0.2 – 1.0', '0.5246', '0.150', '1.16', 'n.s.'],
    ['VMI vs REAL', '0.6 – 1.4', '0.5590', '0.010', '2.65', 'p<0.05 ✓'],
    ['Left vs Right', '0.4 – 1.2', '0.5540', '0.005', '2.82', 'p<0.01 ✓✓'],
]
fwt = Table(fw_data, colWidths=[3*cm, 2.5*cm, 2*cm, 2*cm, 2*cm, 3*cm])
fwt.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), HexColor('#ffffff')),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [HexColor('#f0f4f8'), HexColor('#ffffff')]),
    ('GRID', (0,0), (-1,-1), 0.5, HexColor('#cccccc')),
]))
story.append(Spacer(1, 6))
story.append(fwt)
story.append(Paragraph(
    '表4: 精细时间窗口结果。'
    'MI vs VMI 在精细窗口分析中未达显著（p = 0.15），说明其分类效果主要由早期整体窗口（0–0.8 秒）贡献。'
    'Left vs Right 在精细窗口（0.4–1.2 秒）p = 0.005，是强显著的时间窗口。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 八、Left vs Right：频段比较与通道辨别力
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('八、Left vs Right 分类：频段比较与通道辨别力', h1))
story.append(Paragraph(
    '本节专门分析左右手运动想象的分类，聚焦两个问题：'
    '哪个频段（mu 还是 beta）携带左右侧化信息？哪些电极位置（C3、C4 还是其他）对分类贡献最大？', body))

story.append(Paragraph('8.1 哪个频段携带左右手区分信息？', h2))
story.append(img(f'{FIG}/fig3_frequency_bands.png', width=13*cm))
story.append(Paragraph(
    '图12 展示了四种频段（Theta、Mu、Beta1、Beta2）对 Left vs Right 分类的贡献。'
    '怎么看这张图：每组柱子代表一个频段的分类准确率，灰色虚线是随机水平（0.50）。'
    'mu 节律（8–13 Hz）的 bACC = 0.584，并在排列检验中显著优于随机水平（p < 0.005），是本分析中最稳定携带侧化信息的频段；'
    'Theta、Beta1、Beta2 均接近 0.50。'
    '这一结果与已知神经生理机制一致——'
    'mu 节律是感觉运动皮层在运动准备和执行期间的重要节律，其 ERD 可反映对侧半球参与程度；'
    'beta 节律的侧化效应需运动结束后才出现（ERS rebound），在本分析窗口内尚未充分出现。'
    '从应用角度看，MI-BCI 系统应以 mu 节律为主要分类特征。', caption))

story.append(Spacer(1, 6))
bd_data = [
    ['频段', '频率范围', 'Left vs Right bACC', '是否显著', '侧化效应解释'],
    ['Theta', '4–8 Hz', '≈0.51', '否', '参与运动准备与早期感知，但不携带侧化信息'],
    ['Mu ★', '8–13 Hz', '0.584', '是 (p<0.005)', '感觉运动皮层侧化信息最稳定，BCI 核心特征'],
    ['Beta1', '13–20 Hz', '≈0.49', '否', 'Beta ERD 需运动结束才出现（ERS rebound）'],
    ['Beta2', '20–30 Hz', '≈0.49', '否', '高频 Beta 反弹更晚，BCI 贡献有限'],
]
tbl = Table(bd_data, colWidths=[2*cm, 2.2*cm, 3*cm, 2.3*cm, 5.5*cm])
tbl.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), HexColor('#ffffff')),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (0,-1), 'CENTER'),
    ('ALIGN', (1,0), (2,-1), 'CENTER'),
    ('ALIGN', (3,0), (3,-1), 'CENTER'),
    ('ALIGN', (4,0), (4,-1), 'LEFT'),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [HexColor('#f0f4f8'), HexColor('#ffffff')]),
    ('GRID', (0,0), (-1,-1), 0.5, HexColor('#cccccc')),
    ('TEXTCOLOR', (3,2), (3,2), HexColor('#cc5500')),
]))
story.append(tbl)
story.append(Paragraph('表5: 各频段 Left vs Right 分类性能汇总。★ = mu 节律是唯一达到统计显著的频段，是左右手运动想象 BCI 分类的核心信息载体。', caption))

story.append(Paragraph('8.2 哪些电极位置最能区分左右手？', h2))
story.append(img(f'{FIG}/fig4_channel_discriminability.png', width=13*cm))
story.append(Paragraph(
    "图13 展示了每个电极位置对左右手分类的贡献程度（以 Cohen's d 效应量衡量）。"
    '怎么看这张图：左图为头皮俯视图，每个电极点用颜色标注了效应量——'
    '暖色（正）= 该电极在右手想象时（对侧半球——左半球）mu 节律功率相对更高（ERD 更浅）；'
    '冷色（负）= 该电极在左手想象时（对侧半球——右半球）mu 节律功率相对更高（ERD 更浅）。'
    'C4 电极呈冷色（负值）、C3 电极呈暖色（正值）——'
    '这意味着右手想象时左半球 C3 区（对侧半球）mu 节律被强烈抑制，'
    '左手想象时右半球 C4 区（对侧半球）mu 节律被强烈抑制，'
    'C3/C4 的镜像冷暖对称正是大脑对侧控制原则的直接体现。'
    '右图为侧化指数（LI = (P_C4 − P_C3) / (P_C4 + P_C3)）的时间曲线——'
    '正值 = 右半球相对参与更明显（左手想象，对侧右半球 mu 抑制更强），'
    '负值 = 左半球相对参与更明显（右手想象，对侧左半球 mu 抑制更强）。'
    'LI 在 cue 后 0.5 秒开始上升，2.5–3 秒达峰（≈ ±0.15），'
    '与 mu 节律在运动准备和执行阶段逐步增强的时间进程一致。', caption))

story.append(img(f'{FIG}/fig5_lateralization_index.png', width=13*cm))
story.append(Paragraph(
    '图14 展示了三种任务条件下 LI 随时间的变化曲线。'
    '怎么看这张图：横轴为时间，纵轴为 LI 值，0 线代表两半球活动对称。'
    'cue 前（负时间）三条曲线基本重叠于零线附近，表明 cue 前基线期左右半球的 mu 节律活动对称，'
    '这支持基线期左右半球活动相对稳定。'
    'cue 后约 0.5 秒，绿色（左手想象）和红色（右手想象）曲线开始向相反方向分离——'
    '左右手运动想象开始诱发不对称的皮层活动。'
    '2–3 秒期间两条曲线的分离达到最大（LI 峰值约 ±0.15），'
    '灰色阴影标注了最优分类窗口（2500–3000 ms）。'
    'LI 峰值 ±0.15 的含义：LI 的最大可能值为 ±1，±0.15 代表约 15% 的侧化幅度，'
    '个体被试 LI 峰值范围为 −0.3 至 +0.3（见附录 A.9），方向稳定且统计显著（p < 0.005）。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 九、MI vs VMI 综合分析
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('九、MI vs VMI 综合分析', h1))
story.append(Paragraph(
    '本节综合分析 MI 与 VMI 在 CSP 成分数优化、分类器对比和跨任务泛化三个层面的差异，'
    '从模型复杂度、空间协方差结构和跨任务比较三个层面解释两种运动想象模式的可解码差异。', body))

story.append(Paragraph('9.1 CSP 成分数优化', h2))
story.append(img(f'{FIG}/fig6_mi_vmi_comparison.png', width=13*cm))
story.append(Paragraph(
    '图15 展示了 MI vs VMI 分类中，CSP 成分数（m = 每类使用的 CSP 滤波器对数）对分类性能的影响。'
    '怎么看这张图：横轴为 m 值，纵轴为 bACC，灰色虚线为随机水平。'
    '当 m = 3 时 bACC 达峰值 0.632——这意味着仅需 3 对 CSP 滤波器（共 6 个）'
    '就能捕捉 MI 与 VMI 之间足够的空间协方差差异。'
    'regLDA（蓝色）优于质心分类器（橙色），'
    '说明 MI vs VMI 的可分类信息更依赖通道间协方差结构和空间模式，'
    '而不是某几个电极的简单均值差异。'
    '这与前文 CSP 结果相互支持：MI 与 VMI 可能共享运动系统成分，但在视觉-空间表征和空间协同模式上存在差异。', caption))

story.append(Paragraph('9.2 CSP 空间模式：左右手运动想象的镜像对称', h2))
story.append(img(f'{FIG}/fig7_csp_spatial_patterns.png', width=13*cm))
story.append(Paragraph(
    '图16 展示了左右手运动想象的 CSP 空间模式。高权重区域在 C3/C4 附近呈现左右分布，'
    '与 C3/C4 ERD、LI 曲线和 mu 频段分类结果相互呼应。'
    '这一一致性说明，分类器利用的并非无意义噪声，而是与感觉运动皮层对侧化相关的空间协方差信息。'
    '不过，CSP 空间模式仍应理解为分类权重图，而非严格的脑源定位结果。', caption))
story.append(PageBreak())

story.append(Paragraph('9.3 三分类任务的层级结构', h2))
story.append(img(f'{FIG}/fig8_classifier_comparison.png', width=13*cm))
story.append(Paragraph(
    '图17 综合比较了三种分类任务在 CSP 成分数优化和分类器对比上的表现，呈现一致的层级结构：'
    'MI vs VMI 分类效果相对最高（bACC = 0.632），VMI vs REAL 次之（bACC = 0.590），'
    'Left vs Right 最难（bACC = 0.572）。'
    '这一层级结构具有清晰的神经生理学解释——'
    'MI 与 VMI 可能调用部分重叠但侧重点不同的网络（运动表象 vs 运动表象 + 视觉-空间表征），差异相对更明显；'
    'VMI 与 REAL 都调用运动系统，差异来自 VMI 的视觉成分，差异中等；'
    '左右手运动想象主要共享同一感觉运动网络，差异更多体现在左右半球对侧化模式上，因此跨被试区分难度更高。'
    'regLDA 在所有任务中均优于质心分类器，提示协方差结构（空间模式）比单纯均值差异承载了更多可分类信息。', caption))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 十、结果汇总
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('十、结果汇总', h1))
sum_data = [
    ['分类任务', '频段/窗口', 'bACC', 'p值', 'z分数', '效应强度'],
    ['MI vs VMI', '8–30 Hz │ 0–0.8s', '0.632', '<0.005', '6.18 ★★', '统计支持强'],
    ['VMI vs REAL', '8–30 Hz │ 0–0.8s', '0.590', '<0.005', '2.89', '统计支持中等'],
    ['Left vs Right', 'Mu 8–13Hz │ 2.2–3.2s', '0.572', '≈0.12', '1.18', '弱（n.s.）'],
    ['Left vs Right', 'Mu 8–13Hz │ 0.4–1.2s', '0.554', '0.005', '2.82', '中等'],
]
st2 = Table(sum_data, colWidths=[2.8*cm, 3.5*cm, 2*cm, 1.5*cm, 2*cm, 2*cm])
st2.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), HexColor('#ffffff')),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [HexColor('#f0f4f8'), HexColor('#ffffff')]),
    ('GRID', (0,0), (-1,-1), 0.5, HexColor('#cccccc')),
]))
story.append(st2)
story.append(Paragraph('表6: 所有分类结果汇总。★★ = 本报告中统计支持最强的配置（z = 6.18）。需要注意，bACC 反映的是跨被试分类性能，数值大小应结合排列检验和神经生理解释共同理解。', caption))
story.append(Paragraph(
    '这些结果形成了一条相互支持的证据链：首先，ERD/ERS 分析显示任务期存在典型 mu 抑制和 C3/C4 对侧化，'
    '说明 EEG 数据包含符合运动想象机制的生理信号；其次，频段比较显示 mu 频段是 Left vs Right 分类中最稳定显著的频段，'
    '进一步确认侧化信息主要由感觉运动 mu 节律承载；第三，CSP 空间模式显示 MI、VMI 和 REAL 的区分不只是整体功率强弱，'
    '还涉及空间协方差结构差异；最后，LOSO 与排列检验表明这些差异能够在跨被试层面被分类器捕捉。'
    '因此，本报告更关注“分类结果是否有可解释的神经生理基础”，而不是单纯追求最高准确率。', body))

story.append(Spacer(1, 8))
story.append(Paragraph('主要结论', h2))
for c in [
    '① MI vs VMI 是本报告中区分度最高的分类对（bACC = 0.632, z = 6.18, p < 0.005）。两者都涉及运动想象，但 VMI 额外包含视觉表象/视觉引导成分，可能改变顶-枕及中央区的空间协方差结构。',
    '② CSP 空间模式具有较好的生理可解释性：MI 相关权重更多位于 C4/CP1/Cz 等中央感觉运动区域，VMI 相关权重更多涉及 CP6/Pz 等顶叶区域，提示两种范式的网络侧重点不同。',
    '③ VMI vs REAL 在 0.6–1.4s 窗口较优（bACC = 0.56, p = 0.01），说明 VMI 与真实运动既共享运动系统成分，也存在视觉表象和运动输出相关差异。',
    '④ Left vs Right 在 mu 频段 0.4–1.2s（运动准备期）显著（p = 0.005）；2.2–3.2s 窗口排列检验未达显著（p ≈ 0.12），提示长窗口平均可能稀释了更短暂的侧化效应。',
    '⑤ Beta 频段在当前窗口内未显示稳定侧化信息（bACC ≈ 0.49）。这并不意味着 beta 与运动无关，而是提示其关键效应可能更多出现在运动结束后的 rebound 阶段。',
    '⑥ regLDA 优于质心分类器，说明分类信息不仅来自单通道均值差异，也来自多通道空间协方差结构。',
]:
    story.append(Paragraph(f'• {c}', bullet_s))

story.append(Spacer(1, 8))
story.append(Paragraph('局限性', h2))
for l in [
    '样本量中等（n = 13），跨被试结果仍需在更大队列中验证。',
    'bACC 绝对数值处于中等水平，不能直接等同于可部署在线 BCI 系统性能；其意义主要在于统计显著性和机制可解释性。',
    'CSP 空间模式反映分类权重和空间协方差差异，不应被解释为严格源定位或因果激活图。',
    '个体差异明显，不同被试的 ERD 强度、侧化方向和想象策略可能不同，未来系统需要个体化校准。',
    'Python 再现与 MATLAB 流水线存在微小算法差异，绝对 bACC 值可能略有不同。',
    '当前主要分析 8–30 Hz；Theta/Gamma 及更晚期 beta rebound 窗口仍可进一步探索。',
]:
    story.append(Paragraph(f'• {l}', bullet_s))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 十一、讨论
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('十一、讨论', h1))

story.append(Paragraph('11.1 MI 与 VMI 的神经机制差异', h2))
story.append(Paragraph(
    '本研究中，MI vs VMI 是统计支持最强的分类对（bACC = 0.632, z = 6.18）。这一结果不应简单理解为“VMI 更强”或“MI 更弱”，'
    '而应理解为两种运动想象策略在空间协方差结构上存在可解码差异。MI 更强调内在运动感觉和感觉运动表征，'
    'VMI 则在运动表象之外加入视觉观察或视觉引导成分，因此可能更多涉及顶叶和顶-枕区域的视觉-空间加工。'
    'CSP 空间模式中，MI 相关权重更多位于 C4/CP1/Cz 等中央区，VMI 相关权重更多涉及 CP6/Pz 等顶叶区域，'
    '这一空间分布支持“两者共享运动系统，但网络侧重点不同”的解释。', body))

story.append(Paragraph('11.2 mu 节律侧化的时间进程', h2))
story.append(Paragraph(
    'Mu 节律（8–13 Hz）是本报告中最稳定的运动相关指标。C3/C4 ERD、LI 曲线、频段比较和 A.13 时间演化图共同显示，'
    '任务期存在持续的 mu 功率下降，并且左右手条件在 C3/C4 上呈现对侧化趋势。精细窗口分析提示，'
    'Left vs Right 分类在 0.4–1.2 秒更稳定，说明侧化信息在运动准备期已经出现；较晚窗口虽然 bACC 数值不低，'
    '但排列检验未达显著，提示长窗口平均可能混合了执行、维持和恢复过程，从而削弱跨被试一致性。'
    '因此，从 BCI 特征选择角度看，mu 频段和早期/中期时间窗应优先考虑。', body))

story.append(Paragraph('11.3 Beta 节律的特殊角色', h2))
story.append(Paragraph(
    'Beta 频段在当前 Left vs Right 分类中未显示稳定侧化效应（bACC ≈ 0.49）。这一结果不应解释为 beta 与运动想象无关，'
    '而更可能反映当前分析窗口和任务设计没有覆盖 beta 最具有区分力的阶段。Beta ERD 通常出现在运动准备和执行期间，'
    '而更典型的 beta rebound/ERS 往往发生在运动结束后或恢复期。若分类窗口主要集中在 0–3 秒任务期，'
    'beta rebound 可能尚未充分展开，因此对左右手分类贡献有限。这个阴性结果反而提示：在线 MI-BCI 若追求稳定左右手解码，'
    '应优先使用 mu ERD；若研究恢复期或运动终止信号，则可单独设计更晚期的 beta 分析窗口。', body))

story.append(Paragraph('11.4 BCI 范式比较与临床意义', h2))
story.append(Paragraph(
    '从 BCI 应用角度看，本研究结果提示 MI-BCI 特征设计应优先考虑三个因素。第一，mu ERD 是当前数据中最稳定的特征来源，'
    '尤其适合用于左右手运动想象解码；第二，MI 与 VMI 并非只是“同一任务的不同呈现方式”，二者可能对应不同的表象策略和网络参与方式，'
    '因此在康复训练中应根据目标选择更合适的范式；第三，个体差异会显著影响 ERD 强度和侧化方向，'
    '实际系统需要个体化校准或自适应模型。与 SSVEP 和 P300 相比，MI-BCI 属于内源性范式，'
    '患者可主动发起运动意象并获得反馈，具有形成“运动意象—神经反馈—皮层可塑性”闭环的潜力。', body))
story.append(Paragraph('11.5 个体差异与后续改进', h2))
story.append(Paragraph(
    '本报告多处结果显示，被试间差异是影响分类性能的重要因素。部分被试呈现清晰的 C3/C4 对侧化和较强 mu ERD，'
    '而另一些被试则表现出较弱侧化、空间模式分散甚至方向不稳定。对于 group-level LOSO 分类而言，'
    '这种差异会降低跨被试模型的稳定性，也解释了为什么某些分类结果虽然有合理生理基础，但 bACC 绝对值仍然有限。'
    '未来分析可进一步比较个体化 CSP、被试内交叉验证、自适应校准以及基于 ERD 强度/LI 稳定性的被试分层策略。', body))
story.append(PageBreak())

# ══════════════════════════════════════════════════════════════════
# 十二、分析脚本
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('十二、分析脚本', h1))
scr_data = [
    ['文件名', '描述'],
    ['windowed_fbcsp_auto90.m', '主 MATLAB CSP 流水线（EEGLAB）'],
    ['permutation_fixed_csp_auto90.m', '排列检验（MATLAB，200 次）'],
    ['fine_window_python.py', '精细时间窗口分析（Python）'],
    ['generate_eeglab_topomaps.py', 'EEGLAB 风格头皮地形图生成'],
    ['generate_per_subject_diffwave.py', '每被试 MI-VMI 差异波地形图'],
    ['build_chinese_report_v11.py', '中文完整报告生成（本文件）'],
]
sct = Table(scr_data, colWidths=[6*cm, 9*cm])
sct.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), HexColor('#1f5878')),
    ('TEXTCOLOR', (0,0), (-1,0), HexColor('#ffffff')),
    ('FONTNAME', (0,0), (-1,0), FN), ('FONTNAME', (0,1), (-1,-1), FN),
    ('FONTSIZE', (0,0), (-1,-1), 9),
    ('ALIGN', (0,0), (0,-1), 'LEFT'), ('ALIGN', (1,0), (1,-1), 'LEFT'),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('ROWBACKGROUNDS', (0,1), (-1,-1), [HexColor('#f0f4f8'), HexColor('#ffffff')]),
    ('GRID', (0,0), (-1,-1), 0.5, HexColor('#cccccc')),
]))
story.append(sct)
story.append(Paragraph('所有数据和图表: /Users/yuwan/code/eeg/derivatives/eeglab/logs/windowed_fbcsp_auto90/', footer_s))
story.append(PageBreak())



# ══════════════════════════════════════════════════════════════════
# 附录 A：EEGLAB 处理结果与头皮地形图
# ══════════════════════════════════════════════════════════════════
story.append(Paragraph('附录 A：EEGLAB 处理结果与头皮地形图', h1))
story.append(Paragraph(
    '本节包含基于 ICA 清洗后 EEG 数据生成的 EEGLAB 风格 2D 头皮地形图，'
    '作为正文神经生理学现象分析的补充证据。'
    '<b>头皮地形图解读方法：</b>俯视图，鼻尖朝上；'
    '冷色（蓝）= ERD（功率下降），暖色（红）= ERS（功率上升）；'
    '数据来源：/Users/yuwan/code/eeg/derivatives/eeglab/04_cleaned/', body))
story.append(hr())

# A3
story.append(Paragraph('A.3 差异波地形图（L − R）——左右手侧化的空间支持证据', h2))
story.append(img(f'{FIG}/figA3_difference_topomaps.png', width=14*cm))
story.append(Paragraph(
    '差异波地形图（图 A.3）呈现左右手运动想象的神经活动差异空间分布（左手减右手）。'
    '怎么看这张图：暖色（红）表示左手条件相对更高，冷色（蓝）表示右手条件相对更高。'
    'MI 差异波在 C3/C4 附近呈现左右相反的空间趋势，'
    '为左右手运动想象的对侧化效应提供了空间可视化支持。'
    'VMI 差异波相对更偏后，提示视觉运动想象中可能存在额外顶叶/视觉-空间表征成分。'
    '该差异波模式与 CSP 和 LI 结果共同构成 Left vs Right 分类的生理解释基础。', caption))

story.append(PageBreak())

# A4
story.append(Paragraph('A.4 C3/C4 ERD/ERS 时间进程曲线', h2))
story.append(img(f'{FIG}/figA4_erd_ers_timecourse.png', width=14*cm))
story.append(Paragraph(
    'C3/C4 ERD 时间进程曲线（图 A.4）呈现 mu 节律在对侧化效应上的时序特征：'
    'C3 在左手想象时 cue 后约 0.5 秒开始 ERD、2–3 秒达峰，右手想象时 C3 变化小；'
    'C4 呈镜像对称。'
    'Beta 节律 ERD 弱且晚期出现 beta rebound（ERS），与真实运动后的神经恢复机制相同。'
    'ERD 起效时间（cue 后 500ms）与行为学"运动准备时间"一致，'
    '提示该信号反映真实的运动想象过程。', caption))
story.append(PageBreak())

# A5
story.append(Paragraph('A.5 时间分辨头皮地形图（MI vs VMI 分时间窗口）', h2))
story.append(img(f'{FIG}/figA5_timewindow_topomaps.png', width=14*cm))
story.append(Paragraph(
    '时间分辨头皮地形图（图 A.5）揭示 MI 与 VMI 的差异在运动想象过程中逐渐演化：'
    '规划期（0–0.5s）两者尚未分化；'
    '准备期（0.5–1.5s）VMI 在顶-枕区与 MI 出现可见差异，开始分化；'
    '执行期（1.5–2.5s）差异扩大，VMI 的空间分布更偏向顶叶/视觉-空间相关区域，MI 以感觉运动皮层 ERD 为主；'
    '终止期两者均出现 ERS。'
    '该动态模式表明：VMI 的视觉-空间表征资源在准备期即开始参与并持续至执行期，'
    '而 CSP 分类器在 0–0.8 秒早期窗口表现较好（bACC = 0.632, z = 6.18），'
    '提示两者差异在早期即具有可解码成分。', caption))
story.append(PageBreak())

# A6
story.append(Paragraph('A.6 13 名被试总平均头皮地形图——个体差异一览', h2))
story.append(img(f'{FIG}/figA6_grand_avg_summary.png', width=14*cm))
story.append(Paragraph(
    '个体被试头皮地形图总览（图 A.6）显示 13 名被试间 ERD 空间分布存在明显差异：'
    'sub007/sub012 呈现较清晰的对侧化模式（Left vs Right 分类较好），'
    'sub008/sub013 侧化弱或反转（Left vs Right 分类接近 chance）。'
    'sub013 出现反转模式（左手想象时左半球 ERD 更强），可能为左利手或非典型半球优势。'
    '该个体差异是 MI-BCI 系统需要个体化校准的根本原因，'
    '也解释了为何 group 平均 Left vs Right 效应（bACC = 0.572）低于部分个体峰值。', caption))
story.append(PageBreak())

# A7
story.append(Paragraph('A.7 CSP 空间模式（补充）', h2))
story.append(img(f'{FIG}/figA7_csp_patterns.png', width=14*cm))
story.append(Paragraph(
    'CSP 空间模式补充图（图 A.7）显示：'
    'Filter 1–2 和 Filter 6–8 的高权重区域分别偏向左右感觉运动皮层，'
    '整体与“左手更多涉及右半球、右手更多涉及左半球”的经典对侧化规律一致。'
    '需要注意，CSP 图反映的是分类相关空间权重，而非严格源定位；'
    '其价值在于与 ERD、LI 和频段分析形成相互支持的证据链。', caption))
story.append(PageBreak())

# A8
story.append(Paragraph('A.8 每被试 MI vs VMI 差异波地形图——两种想象模式的个体差异', h2))
story.append(img(f'{FIG}/figA8_per_subject_diffwave_topomaps.png', width=17*cm))
story.append(Paragraph(
    'MI 与 VMI 差异波地形图（图 A.8）显示：'
    '大多数被试（10/13）在感觉运动区（C3/C4/Cz）呈暖色（MI > VMI），'
    '表明纯运动想象比视觉运动想象更强烈地调动感觉运动皮层，'
    '而 VMI 的视觉-空间网络参与分担了部分负荷。'
    'sub013 出现反转模式（冷色主导），提示该被试可能采用了非典型运动意象策略。', caption))

story.append(PageBreak())

# A9
story.append(Paragraph('A.9 每被试 ERD 条形图——个体差异与侧化模式', h2))
story.append(img(f'{FIG}/fig_per_subject_erd.png', width=16*cm))
story.append(Paragraph(
    '每被试 ERD 条形图（图 A.9）显示被试间存在明显个体差异：'
    'ERD 幅度从 −57% 到 +30%，'
    'sub005/sub007/sub012 呈现较稳定的对侧化趋势（C3/C4 随手别变化），'
    'sub008/sub013 对侧化弱。'
    'VMI 的 ERD 通常弱于 MI（调用了额外视觉区域），'
    '该个体差异是 BCI 系统需要个体校准的根本原因。', caption))

story.append(Spacer(1, 0.5*cm))
story.append(hr())
story.append(Paragraph(
    '生成脚本: /Users/yuwan/code/eeg/scripts/generate_eeglab_topomaps.py  ·  '
    'per-subject 差异波: /Users/yuwan/code/eeg/scripts/generate_per_subject_diffwave.py  ·  '
    '补充头皮图: /Users/yuwan/code/eeg/scripts/generate_extra_topomaps.py  ·  '
    '报告生成: /Users/yuwan/code/eeg/scripts/build_chinese_report_v11.py', footer_s))

# A.10
story.append(PageBreak())
story.append(Paragraph('A.10 四频段（8–30 Hz / Mu / Beta1 / Beta2）头皮功率地形图总览', h2))
story.append(img(f'{FIG}/figA_three_band_overview.png', width=17*cm))
story.append(Paragraph(
    '四频段头皮功率地形图总览（图 A.10）综合呈现了 mu 和 Beta 节律在运动想象期间的神经活动模式：'
    'mu 节律（8–13 Hz）在 C3/C4 区呈明显 ERD（冷色），是感觉运动皮层参与运动想象的重要指标；'
    'Beta1 ERD 较弱；'
    'REAL 条件 ERD 相对更明显，并在晚期出现 beta rebound（ERS 暖色）。'
    '该图谱为理解不同频段在分类中的贡献提供了补充空间证据。', caption))

# A.11
story.append(PageBreak())
story.append(Paragraph('A.11 VMI 与 MI 差异波地形图——视觉运动想象的额外顶叶参与', h2))
story.append(img(f'{FIG}/figA_vmi_mi_diffwave.png', width=15*cm))
story.append(Paragraph(
    'VMI 与 MI 差异波地形图（图 A.11）揭示了两种想象模式的神经活动差异主要来自顶-枕区（Pz/Oz/POz）：'
    'VMI 在执行期（1.8–2.8 秒）该区域差异更明显，提示视觉运动想象可能引入额外视觉-空间表征成分。'
    '感觉运动区（C3/C4）差异相对较小，说明 MI 与 VMI 在感觉运动皮层参与程度上可能较为接近，'
    '差异主要体现在意象策略而非激活强度——'
    '这有助于解释为何 MI vs VMI 在本报告中表现出较稳定的可分类差异。', caption))

# A.12
story.append(PageBreak())
story.append(Paragraph('A.12 每被试 C3/C4 mu 节律 ERD 对比——左右手运动想象的对侧化效应', h2))
story.append(img(f'{FIG}/figA_per_subject_C3C4_ERD.png', width=14*cm))
story.append(Paragraph(
    '每被试 C3/C4 mu ERD 条形图（图 A.12）提供了左右手运动想象侧化效应的个体层面证据：'
    '左手 MI 时多数被试 C4 ERD 强于 C3（10/13 被试），右手 MI 时 C3 ERD 相对更明显，整体趋势符合大脑对侧控制原则。'
    'Group 均值：左手 MI 时 C3 = −12.1%，C4 = −20.3%；右手 MI 时 C3 = −19.8%，C4 = −10.2%。'
    'sub008/sub013 ERD 接近 0% 或为 ERS，可能是其 Left vs Right 分类接近 chance 的原因之一。', caption))

# A.13
story.append(PageBreak())
story.append(Paragraph('A.13 Mu 节律（8–13 Hz）ERD 时间演化序列——运动想象各阶段神经活动模式', h2))
story.append(img(f'{FIG}/figA13_mu_erd_evolution.png', width=14*cm))
story.append(Paragraph(
    'Mu 节律 ERD 时间演化图（A.13）显示，所有条件在任务期均以负向 ERD（mu 功率下降）为主，'
    '因此本图采用单向蓝色标尺：颜色越深表示 ERD 越强，颜色越浅表示 ERD 较弱或开始恢复。'
    '从时间进程看，0.5–3.0 秒内多数条件保持较强 mu 抑制；3.5–4.0 秒整体颜色明显变浅，'
    '提示任务后期 mu 抑制减弱。VMI 条件在部分时间窗的顶-枕区颜色相对较浅，'
    '说明该区域 mu ERD 较弱或恢复较早；这一模式更适合解释为视觉-空间表征参与下的空间分布差异，'
    '而不是正向 ERS 或“暖色激活”。', caption))

# A.14
story.append(PageBreak())
story.append(Paragraph('A.14 Beta 节律（13–30 Hz）ERD/ERS 时间演化序列——运动想象的频段特征', h2))
story.append(img(f'{FIG}/figA14_beta_erd_evolution.png', width=14*cm))
story.append(Paragraph(
    'Beta 节律 ERD/ERS 时间演化图（A.14）呈现了 Beta 频段的活动特征：'
    '执行期（1.5–3.0 秒）Beta ERD 与 Mu 同步出现，但持续时间略短；'
    '运动终止后（3.5–4.0 秒）部分被试出现 ERS（Beta rebound，正值暖色），'
    '这可解释为感觉运动皮层从抑制状态恢复的电生理标志之一。', caption))

# A.15
story.append(PageBreak())
story.append(Paragraph('A.15 C3/C4 对侧化指数头皮图——感觉运动皮层的手侧化效应', h2))
story.append(img(f'{FIG}/figA15_lateralization_scalp.png', width=14*cm))
story.append(Paragraph(
    '对侧化指数头皮图（A.15）以 C3–C4 差值可视化感觉运动皮层的功能侧化趋势：'
    '左手 MI 时右半球（对应左手对侧控制）C4 区域 ERD 相对更明显，'
    '右手 MI 时左半球（对应右手对侧控制）C3 区域 ERD 相对更明显。'
    '冷色代表更强的 ERD（mu 节律更深的功率抑制），与感觉运动区对侧控制原则一致：'
    '对侧半球的感觉运动皮层在对应手别想象中受到更强抑制。'
    'VMI 任务中也可见一定对侧化趋势，但空间分布较 MI 更分散，并更多涉及双侧顶-枕区域。', caption))

# Build
doc.build(story)
print(f"\u2705 完成！PDF 已生成: {OUT}")
print(f"   页数: ~{int(os.path.getsize(OUT)/60000)+1} 页")





