# ConvBoost-Ridge-HAR

**Inference-Time Closed-Form Ridge Imputation for Sensor-Fault-Tolerant Activity Recognition**

基于 [ConvBoost (IMWUT 2023)](https://github.com/sshao2013/ConvBoost) 复现并扩展的传感器缺失容错人体行为识别（HAR）项目。针对可穿戴感知部署中常见的推理期传感器断连与多通道丢包问题，提出**零重训、即插即用的推理期闭式岭回归跨通道补全模块（`RidgeImputer`）**，在 **OPP（79 通道）** 与 **PAMAP2（52 通道）** 两个基准数据集上完成 3 随机种子严格配对验证，并提供完整可运行源码、定量评测结果与离线/在线交互式演示页面。

---

## 核心方法

原论文 ConvBoost 以 `CNN-3L` 为骨架，在训练期引入 `R-Frame`、`C-Drop` 与 `Mix-up` 并做验证集 Top-20 集成推理，但在推理阶段面对传感器断连只能将缺失通道直接置零。

本项目在 `frame_wise/ridge_imputer.py` 中引入轻量级推理期统计重构模块：

1. **离线统计（仅训练集）**：在 Z-score 标准化后的训练集 $X_{\text{train}} \in \mathbb{R}^{N \times D}$ 上一次性估计通道均值 $\mu \in \mathbb{R}^D$ 与协方差矩阵 $\Sigma \in \mathbb{R}^{D \times D}$。
2. **在线闭式补全**：推理时给定缺失通道集合 $M$ 与正常观测集合 $O = \{0, \dots, D-1\} \setminus M$，求解带正则化（$\lambda = 0.01$）的闭式岭回归权重并实时重构缺失波形：

$$W_{O \to M} = (\Sigma_{OO} + \lambda I)^{-1} \Sigma_{OM}, \qquad b_M = \mu_M - \mu_O W_{O \to M}, \qquad \hat{X}_{:, M} = X_{:, O} W_{O \to M} + b_M$$

补全后的完整多通道窗口直接送入原版 ConvBoost Top-20 集成模型完成推理，适配任意连续缺失、随机分散缺失及整块物理 IMU 断连，无需重新训练网络。

---

## 核心实验结果（3 随机种子均值，Macro-F1 %）

所有实验在 `CNN-3L (256 ch)` + Top-20 集成 + 随机种子 `{42, 43, 44}` 下严格配对评测，原始数据见 `results/` 目录。

### 1. OPP 数据集（79 通道 · 18 类厨房手势）
无故障完整通道基线：论文原版 **71.11%**（无 C-Drop 基础模型 **69.29%**）。

| 推理期故障模式 | 缺失通道 | 论文原版 ConvBoost（断连置零） | **本文改进（+ 岭回归补全）** | **相对原论文提升** | 最差故障位置（原版 → 本文） | 无 C-Drop 基础模型（置零 → +岭回归） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 连续缺失 | 8 (10.1%) | 63.84 | **66.86** | **+3.02 pp** | 52.05 → **61.61** (+9.56) | 56.87 → 65.51 (+8.65) |
| 连续缺失 | 16 (20.3%) | 61.40 | **63.30** | **+1.90 pp** | 51.54 → **56.45** (+4.90) | 47.99 → 60.25 (+12.26) |
| 分散缺失 | 8 (10.1%) | 62.27 | **68.27** | **+6.00 pp** | 55.14 → **67.57** (+12.43) | 55.23 → 67.17 (+11.94) |
| 分散缺失 | 16 (20.3%) | 56.94 | **66.03** | **+9.10 pp** | 47.26 → **62.92** (+15.66) | 50.96 → 64.50 (+13.53) |

### 2. PAMAP2 数据集（52 通道 · 心率 + 手腕/胸口/脚踝三部位 IMU）
无故障完整通道基线：论文原版 **90.60%**（无 C-Drop 基础模型 **92.00%**）。

| 推理期故障模式 | 缺失通道 | 论文原版 ConvBoost（断连置零） | **本文改进（+ 岭回归补全）** | **相对原论文提升** | 无 C-Drop 基础模型（置零 → +岭回归） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 连续缺失 | 5 (9.6%) | 89.51 | **90.46** | **+0.95 pp** | 86.50 → 90.03 (+3.52) |
| 连续缺失 | 10 (19.2%) | 89.18 | **90.27** | **+1.09 pp** | 84.63 → 89.27 (+4.64) |
| 分散缺失 | 5 (9.6%) | 91.44 | 90.49 | -0.95 pp | 90.20 → 90.46 (+0.26) |
| 分散缺失 | 10 (19.2%) | 89.41 | 89.04 | -0.36 pp | 87.10 → 89.42 (+2.32) |
| **整块物理 IMU 均值** | **17 (32.7%)** | **87.21** | **89.35** | **+2.14 pp** | **71.46 → 84.80 (+13.33)** |
| ↳ 手腕 IMU 掉线 | 17 (Ch 1–17) | 85.06 | **86.39** | **+1.33 pp** | 66.45 → 83.98 (+17.53) |
| ↳ 胸口 IMU 掉线 | 17 (Ch 18–34) | 87.98 | **89.27** | **+1.29 pp** | 73.01 → 81.77 (+8.77) |
| ↳ 脚踝 IMU 掉线 | 17 (Ch 35–51) | 88.59 | **92.39** | **+3.80 pp** | 74.93 → 88.64 (+13.70) |

---

## 可视化结果与交互式演示

### 交互式演示页面（`docs/index.html`）
- **本地离线运行**：直接用浏览器打开 [`docs/index.html`](docs/index.html) 即可体验，内置 OPP 6 段 + PAMAP2 6 段共 **12 段真实连续测试流**、交互式人体 IMU 断连拓扑图、缺失波形实时重构对比、三行活动识别时间轴及任意时刻 Top-5 概率透视。
- **在线托管（GitHub Pages）**：在 GitHub 仓库 `Settings -> Pages -> Deploy from a branch` 选择 `main` 分支的 `/docs` 目录，即可自动生成在线演示网址。

### 关键结果图预览

<p align="center">
  <img src="results/figures/fig2_interaction_benchmark.png" alt="双数据集2x2交互与物理IMU断连对比" width="96%"/>
</p>

<p align="center">
  <img src="results/figures/fig3b_pamap2_rescue_case.png" alt="PAMAP2整块脚踝IMU掉线恢复案例" width="96%"/>
</p>

更多高清图见 `results/figures/`（通道相关性热力图 `fig1`、OPP 端到端恢复案例 `fig3a`、分活动类别恢复哑铃图 `fig4`），完整文档见：
- 方法原理文档：[`docs/method.md`](docs/method.md)
- 完整技术报告：[`docs/report.md`](docs/report.md)

---

## 仓库结构

```text
ConvBoost-Ridge-HAR/
├── README.md
├── LICENSE
├── requirements.txt
├── Dataset/                         # 放置 OPP/Opp79.mat 与 PAMAP2/PAMAP2.mat（见 Dataset/README.md）
├── docs/
│   ├── index.html                   # 离线/GitHub Pages 交互式行为识别演示页面
│   ├── method.md                    # 方法原理与数学推导详解
│   └── report.md                    # 完整课程技术报告
├── results/
│   ├── figures/                     # 5 张 300 DPI 结果分析图
│   ├── opp/                         # OPP 3 种子定量评测 CSV
│   ├── pamap2/                      # PAMAP2 3 种子定量评测 CSV（含物理 IMU 掉线）
│   └── per_class_f1.csv             # 双数据集分活动类别 Macro-F1 汇总
└── frame_wise/                      # 完整可运行训练、评测与可视化生成源码
    ├── data/                        # 数据加载与滑窗预处理
    ├── models/                      # CNN-3L / DCL-3L / RCNN 模型定义
    ├── Utils/                       # Mix-up、DataLoader 与日志工具
    ├── ridge_imputer.py             # 核心模块：闭式岭回归跨通道补全（RidgeImputer）
    ├── main.py / train.py / ensemble.py / cfg_data.py
    ├── run_cdrop_experiments.py     # OPP 3 种子配对训练（no-cdrop + fixed）
    ├── run_pamap2_experiments.py    # PAMAP2 3 种子配对训练（no-cdrop + fixed）
    ├── compare_cdrop_ridge_interaction.py   # OPP 2×2 交互与 Worst-Case 评测
    ├── compare_pamap2_ridge_interaction.py  # PAMAP2 2×2 交互与物理 IMU 断连评测
    ├── export_viz_data.py           # 导出真实测试流波形、轨迹与分活动 F1
    ├── generate_figures.py          # 生成 5 张高清静态图
    └── build_interactive_demo.py    # 构建离线交互演示页面
```

---

## 快速复现

### 1. 环境安装
推荐 Python 3.8 + PyTorch（GPU 可选但推荐）：

```bash
conda create -n convboost38 python=3.8 -y
conda activate convboost38

# 按本机 CUDA 版本安装 PyTorch（示例为 CUDA 12.1）
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. 下载数据
按 [`Dataset/README.md`](Dataset/README.md) 下载 `Opp79.mat` 与 `PAMAP2.mat`，放入 `Dataset/OPP/` 与 `Dataset/PAMAP2/`。

### 3. 训练与评测
```bash
cd frame_wise

# OPP：3 种子配对训练 + 2×2 交互与岭回归补全评测
python -u run_cdrop_experiments.py
python -u compare_cdrop_ridge_interaction.py

# PAMAP2：3 种子配对训练 + 2×2 交互与三块物理 IMU 断连评测
python -u run_pamap2_experiments.py
python -u compare_pamap2_ridge_interaction.py

# 重新导出推理轨迹、高清图与交互式网页（输出至 frame_wise/report/）
python -u export_viz_data.py
python generate_figures.py
python build_interactive_demo.py
```

---

## 致谢与引用

本项目基于官方开源仓库 [sshao2013/ConvBoost](https://github.com/sshao2013/ConvBoost) 复现并扩展：

```bibtex
@article{10.1145/3596234,
  author  = {Shao, Shuai and Guan, Yu and Zhai, Bing and Missier, Paolo and Pl\"{o}tz, Thomas},
  title   = {ConvBoost: Boosting ConvNets for Sensor-based Activity Recognition},
  journal = {Proc. ACM Interact. Mob. Wearable Ubiquitous Technol.},
  volume  = {7},
  number  = {2},
  year    = {2023},
  pages   = {75},
  doi     = {10.1145/3596234}
}
```
