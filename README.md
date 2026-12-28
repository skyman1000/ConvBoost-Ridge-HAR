# ConvBoost-Ridge-HAR

基于 [ConvBoost (IMWUT 2023)](https://github.com/sshao2013/ConvBoost) 复现，并加入**推理期闭式岭回归跨通道补全（`RidgeImputer`）**，用于缓解可穿戴传感器断连或通道缺失时的行为识别退化。

## 方法

仅用标准化后的训练集 $X_{\text{train}} \in \mathbb{R}^{N \times D}$ 计算通道均值 $\mu$ 与协方差矩阵 $\Sigma$。推理时给定缺失通道集合 $M$ 与在线通道集合 $O$，按闭式岭回归（$\lambda = 0.01$）在线重构缺失通道后直接送入原版 ConvBoost Top-20 集成模型（无需重训）：

$$W_{O \to M} = (\Sigma_{OO} + \lambda I)^{-1}\Sigma_{OM}, \quad b_M = \mu_M - \mu_O W_{O \to M}, \quad \hat{X}_{:,M} = X_{:,O} W_{O \to M} + b_M$$

实现见 [`frame_wise/ridge_imputer.py`](frame_wise/ridge_imputer.py)。

## 实验结果（3 种子均值，Macro-F1 %）

模型统一为 `CNN-3L (256)` + Top-20 集成，随机种子 `42 / 43 / 44`。原始 CSV 与高清图见 [`results/`](results/)。

### OPP（79 通道，无缺失基线：原版 71.11% / 无 C-Drop 69.29%）

| 故障模式 | 缺失通道 | 论文原版（置零） | + 岭回归补全 | 提升 | 最差位置（原版 → 补全） | 无 C-Drop（置零 → 补全） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 连续缺失 | 8 (10.1%) | 63.84 | **66.86** | +3.02 | 52.05 → **61.61** | 56.87 → 65.51 |
| 连续缺失 | 16 (20.3%) | 61.40 | **63.30** | +1.90 | 51.54 → **56.45** | 47.99 → 60.25 |
| 分散缺失 | 8 (10.1%) | 62.27 | **68.27** | +6.00 | 55.14 → **67.57** | 55.23 → 67.17 |
| 分散缺失 | 16 (20.3%) | 56.94 | **66.03** | +9.10 | 47.26 → **62.92** | 50.96 → 64.50 |

### PAMAP2（52 通道，无缺失基线：原版 90.60% / 无 C-Drop 92.00%）

| 故障模式 | 缺失通道 | 论文原版（置零） | + 岭回归补全 | 提升 | 无 C-Drop（置零 → 补全） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 连续缺失 | 5 (9.6%) | 89.51 | **90.46** | +0.95 | 86.50 → 90.03 |
| 连续缺失 | 10 (19.2%) | 89.18 | **90.27** | +1.09 | 84.63 → 89.27 |
| 分散缺失 | 5 (9.6%) | 91.44 | 90.49 | -0.95 | 90.20 → 90.46 |
| 分散缺失 | 10 (19.2%) | 89.41 | 89.04 | -0.36 | 87.10 → 89.42 |
| 手腕 IMU 掉线 | 17 (Ch 1–17) | 85.06 | **86.39** | +1.33 | 66.45 → 83.98 |
| 胸口 IMU 掉线 | 17 (Ch 18–34) | 87.98 | **89.27** | +1.29 | 73.01 → 81.77 |
| 脚踝 IMU 掉线 | 17 (Ch 35–51) | 88.59 | **92.39** | +3.80 | 74.93 → 88.64 |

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
