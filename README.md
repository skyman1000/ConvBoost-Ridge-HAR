# ConvBoost-Ridge-HAR

基于 [ConvBoost (IMWUT 2023)](https://github.com/sshao2013/ConvBoost) 复现，并加入**推理期闭式岭回归跨通道补全（`RidgeImputer`）**，用于缓解可穿戴传感器断连或通道缺失时的行为识别退化。

## 方法

仅用标准化后的训练集统计通道均值 `μ` 与协方差矩阵 `Σ`。推理时给定缺失通道集合 `M` 与在线通道集合 `O`，通过闭式岭回归（`λ = 0.01`）在线重构缺失通道波形，再直接送入原版 ConvBoost Top-20 集成模型完成识别（无需重新训练）：

```text
W = (Σ_OO + λI)^(-1) · Σ_OM
b = μ_M - μ_O · W
X_hat_M = X_O · W + b
```

实现见 [`frame_wise/ridge_imputer.py`](frame_wise/ridge_imputer.py)。

## 实验结果（3 种子均值，Macro-F1 %）

在 OPP 与 PAMAP2 两个公开数据集上，按随机种子 `42 / 43 / 44` 配对评测。完整结果 CSV 与高清图见 [`results/`](results/)。

### OPP（79 通道，无缺失基线：71.11%）

| 故障模式 | 缺失通道 | 论文原版（置零） | + 岭回归补全 | 提升 | 最差位置（原版 → 补全） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 连续缺失 | 8 (10.1%) | 63.84 | **66.86** | +3.02 | 52.05 → **61.61** |
| 连续缺失 | 16 (20.3%) | 61.40 | **63.30** | +1.90 | 51.54 → **56.45** |
| 分散缺失 | 8 (10.1%) | 62.27 | **68.27** | +6.00 | 55.14 → **67.57** |
| 分散缺失 | 16 (20.3%) | 56.94 | **66.03** | +9.10 | 47.26 → **62.92** |

### PAMAP2（52 通道，无缺失基线：90.60%）

| 故障模式 | 缺失通道 | 论文原版（置零） | + 岭回归补全 | 提升 |
| :--- | :---: | :---: | :---: | :---: |
| 连续缺失 | 5 (9.6%) | 89.51 | **90.46** | +0.95 |
| 连续缺失 | 10 (19.2%) | 89.18 | **90.27** | +1.09 |
| 分散缺失 | 5 (9.6%) | 91.44 | 90.49 | -0.95 |
| 分散缺失 | 10 (19.2%) | 89.41 | 89.04 | -0.36 |
| 手腕 IMU 掉线 | 17 (Ch 1–17) | 85.06 | **86.39** | +1.33 |
| 胸口 IMU 掉线 | 17 (Ch 18–34) | 87.98 | **89.27** | +1.29 |
| 脚踝 IMU 掉线 | 17 (Ch 35–51) | 88.59 | **92.39** | +3.80 |

<p align="center">
  <img src="results/figures/fig2_interaction_benchmark.png" width="95%"/>
</p>
<p align="center">
  <img src="results/figures/fig3b_pamap2_rescue_case.png" width="95%"/>
</p>

## 演示与汇报资料

- **交互式演示页面**：[`docs/index.html`](docs/index.html)（浏览器直接离线打开，或在 GitHub Pages 中启用 `/docs` 在线访问）
- **汇报 PPT**：
  - [`docs/ConvBoost_技术方案.pptx`](docs/ConvBoost_技术方案.pptx)
  - [`docs/ConvBoost_系统展示汇报.pptx`](docs/ConvBoost_系统展示汇报.pptx)

## 运行方式

### 1. 环境与数据

```bash
conda create -n convboost38 python=3.8 -y
conda activate convboost38
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

按 [`Dataset/README.md`](Dataset/README.md) 下载 `Opp79.mat` 和 `PAMAP2.mat`，放入 `Dataset/OPP/` 与 `Dataset/PAMAP2/`。

### 2. 训练、评测与生成图表

```bash
cd frame_wise

# OPP 3 种子训练与评测
python -u run_cdrop_experiments.py
python -u compare_cdrop_ridge_interaction.py

# PAMAP2 3 种子训练与评测
python -u run_pamap2_experiments.py
python -u compare_pamap2_ridge_interaction.py

# 导出推理轨迹、重新生成图与交互页面（输出至 frame_wise/report/）
python -u export_viz_data.py
python generate_figures.py
python build_interactive_demo.py
```

## 参考仓库

基于 [sshao2013/ConvBoost](https://github.com/sshao2013/ConvBoost)（*Proc. ACM Interact. Mob. Wearable Ubiquitous Technol.*, 2023）。
