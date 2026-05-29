# EEG 项目文件说明

本文件夹为方瑜 EEG 运动想象/视觉运动想象分析项目的上传版。

## 本次上传范围

本次上传包含 EEG 项目的代码、数据检查脚本、处理流程说明、Python/MATLAB/EEGLAB 分析脚本、导出 figures、统计结果、日志、QC 文件以及原始/验证数据目录。

按照要求，本上传包：

1. **不包含 `manuscript/` 文件夹**：历史 PDF 报告、LaTeX/HTML/Markdown 报告稿不在包内。
2. **EEGLAB `.set/.fdt` 阶段文件只保留 ICA 后、完成标注并去除成分后的版本**：即主要保留 `derivatives/eeglab/04_cleaned/`。
3. 不再上传中间 `.set` 阶段目录，例如 `01_preica/`、`02_ica/`、`03_iclabel/`、`03_iclabel_auto80/`、`05_epoched/`，以避免包体过大和版本混乱。
4. 其他非 manuscript、非中间 set 阶段的文件正常保留。

## 主要目录说明

- `Test_data_verify/`：用于验证与复现分析流程的 EEG 原始/验证数据文件。
- `derivatives/eeglab/04_cleaned/`：ICA 后、ICLabel/人工规则处理后，去除成分后的 EEGLAB 数据版本；包含配套 `.set` 与 `.fdt` 文件。
- `derivatives/eeglab/logs/`：EEGLAB 处理日志和特征/统计输出。
- `derivatives/eeglab/qc/`：质量控制相关输出。
- `figures/`：分析与展示使用的图片，包括头皮图、ERD/ERS 曲线、CSP 图、统计图等。
- `scripts/`：数据检查、EEGLAB 流程、图表生成、统计分析和调试脚本。
- `EEGLAB_500Hz_processing_plan.md`：EEGLAB 500 Hz 统一处理方案说明。
- `lr_left_vs_right_analysis_report.md`：左右手运动想象分析过程说明。

## 使用说明

1. 如需查看最终可用的 EEGLAB 数据，优先打开 `derivatives/eeglab/04_cleaned/` 中的 `.set` 文件。
2. `.set` 文件通常需要同名或对应 `.fdt` 文件配套存在，不能只复制 `.set`。
3. 如需追溯处理方案，先看 `EEGLAB_500Hz_processing_plan.md`。
4. 如需复现图表或统计结果，可查看 `scripts/` 和 `derivatives/eeglab/logs/`。
5. 最终论文/报告稿不在本上传包中，如需报告请从本地 `manuscript/` 文件夹另行导出指定版本。

## 备注

该上传包用于课程/项目交接与备份，重点保留可复用的清理后 EEGLAB 数据、原始验证数据、分析脚本、图表和日志；删除了 manuscript 报告稿以及不必要的中间 set 阶段数据。