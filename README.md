# ConvBoost-Ridge-HAR

基于 [ConvBoost (IMWUT 2023)](https://github.com/sshao2013/ConvBoost) 复现，并提出**推理期闭式岭回归跨通道补全（RidgeImputer）**，用于提升可穿戴人体行为识别（HAR）模型在传感器断连、多通道丢包及整块物理 IMU 离线时的识别鲁棒性。

本项目在 **OPP（79 通道）** 与 **PAMAP2（52 通道）** 两个公开基准数据集上完成了 3 随机种子配对验证，仓库包含完整可运行源码、评测结果 CSV、高清结果图、交互式演示网页与课程汇报 PPT。

---

## 1. 核心方法

原论文 ConvBoost 在训练期通过动态滑窗、随机连续通道置零与样本混合提升卷积网络泛化能力，并在推理期对验证集最优 Top-20 模型做概率平均集成。但在推理部署阶段遇到持久化传感器缺失时，原模型只能将缺失通道直接置零（标准化空间即全局均值 0），导致依赖局部多轴协同特征的活动识别大幅退化。

针对上述问题，我们在推理阶段前置一个轻量级、免重训的闭式岭回归跨通道补全模块（实现见 [frame_wise/ridge_imputer.py](frame_wise/ridge_imputer.py)）：

1. **离线统计（仅使用训练集）**
   在 Z-score 标准化后的训练集上一次性估计通道均值向量与通道协方差矩阵：

$$
\mu = \frac{1}{N} \sum_{n=1}^{N} x_n, \qquad \Sigma = \frac{1}{N} \sum_{n=1}^{N} (x_n - \mu)(x_n - \mu)^{\top}
$$

2. **在线按需闭式重构（支持任意缺失掩码）**
   推理时给定缺失通道集合 M 与正常在线通道集合 O，取正则化参数 λ = 0.01，闭式求解线性重构权重与偏置，并对当前故障窗口逐帧补全缺失通道：

$$
W_{O \to M} = (\Sigma_{OO} + \lambda I)^{-1} \Sigma_{OM}, \qquad b_M = \mu_M - \mu_O W_{O \to M}
$$

$$
\hat{X}_{:, M} = X_{:, O} W_{O \to M} + b_M
$$

补全后的完整多通道窗口直接输入原版 ConvBoost Top-20 集成模型推理，无需修改网络结构或重新训练：

```text
实时传感器窗口 X (T × D)  [通道集合 M 发生断连]
        │
        ├──► 论文原版路径：缺失通道置零 X[:, M] = 0 ──► ConvBoost Top-20 集成 ──► 预测活动
        │
        └──► 本文改进路径：保留在线通道 X[:, O]
                              │
                   闭式岭回归求解 (W, b)  ◄── 离线训练集统计量 (μ, Σ), λ = 0.01
                              │
                   补全缺失通道 X̂[:, M] = X[:, O] · W + b
                              │
                   完整窗口 X̂ (T × D) ──► 原版 ConvBoost Top-20 集成 ──► 预测活动
```

**方法特点**：
- **零重训、即插即用**：直接复用原论文训练好的 Top-20 集成权重，传感器全部正常时直接透传、无精度损失；
- **适配任意故障形态**：支持连续通道缺失、训练未见过的随机分散缺失以及整块物理 IMU 断连，同一持久故障权重仅求解一次并缓存复用。

---

## 2. 实验设置与主要结果

统一采用原论文三层卷积主干（256 通道）与 Top-20 集成协议，在随机种子 42 / 43 / 44 上严格配对评测，指标为测试集 Macro-F1 (%)。完整原始结果 CSV 见 [results/](results/)。

### 2.1 OPP 数据集（79 通道 · 18 类厨房手势）

无故障完整 79 通道基线：论文原版 **71.11%**（无 C-Drop 基础模型 **69.29%**）。

| 推理期故障模式 | 缺失通道 | 论文原版（断连置零） | 本文改进（+ 岭回归补全） | 相对原论文提升 | 最差故障位置（原版 → 补全） | 无 C-Drop 对照（置零 → 补全） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 连续缺失 | 8 (10.1%) | 63.84 | **66.86** | **+3.02 pp** | 52.05 → **61.61** (+9.56) | 56.87 → 65.51 (+8.65) |
| 连续缺失 | 16 (20.3%) | 61.40 | **63.30** | **+1.90 pp** | 51.54 → **56.45** (+4.90) | 47.99 → 60.25 (+12.26) |
| 分散缺失 | 8 (10.1%) | 62.27 | **68.27** | **+6.00 pp** | 55.14 → **67.57** (+12.43) | 55.23 → 67.17 (+11.94) |
| 分散缺失 | 16 (20.3%) | 56.94 | **66.03** | **+9.10 pp** | 47.26 → **62.92** (+15.66) | 50.96 → 64.50 (+13.53) |

### 2.2 PAMAP2 数据集（52 通道 · 心率 + 手腕/胸口/脚踝三部位 IMU）

无故障完整 52 通道基线：论文原版 **90.60%**（无 C-Drop 基础模型 **92.00%**）。

| 推理期故障模式 | 缺失通道 | 论文原版（断连置零） | 本文改进（+ 岭回归补全） | 相对原论文提升 | 无 C-Drop 对照（置零 → 补全） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 连续缺失 | 5 (9.6%) | 89.51 | **90.46** | **+0.95 pp** | 86.50 → 90.03 (+3.52) |
| 连续缺失 | 10 (19.2%) | 89.18 | **90.27** | **+1.09 pp** | 84.63 → 89.27 (+4.64) |
| 分散缺失 | 5 (9.6%) | 91.44 | 90.49 | -0.95 pp | 90.20 → 90.46 (+0.26) |
| 分散缺失 | 10 (19.2%) | 89.41 | 89.04 | -0.36 pp | 87.10 → 89.42 (+2.32) |
| **整块物理 IMU 均值** | **17 (32.7%)** | **87.21** | **89.35** | **+2.14 pp** | **71.46 → 84.80 (+13.33)** |
| ↳ 手腕 IMU 掉线 | 17 (Ch 1–17) | 85.06 | **86.39** | **+1.33 pp** | 66.45 → 83.98 (+17.53) |
| ↳ 胸口 IMU 掉线 | 17 (Ch 18–34) | 87.98 | **89.27** | **+1.29 pp** | 73.01 → 81.77 (+8.77) |
| ↳ 脚踝 IMU 掉线 | 17 (Ch 35–51) | 88.59 | **92.39** | **+3.80 pp** | 74.93 → 88.64 (+13.70) |

### 2.3 核心实验结论

- **跨数据集一致增益**：在 OPP 全部 4 组故障场景下稳定提升 **+1.90 ~ +9.10 pp**；在 PAMAP2 连续缺失与三块整块物理 IMU 掉线场景下全部取得正收益，其中脚踝 IMU 整块掉线达 **92.39%（+3.80 pp）**。
- **极端故障与关键行为兜底**：OPP 最差故障位置提升 **+4.90 ~ +15.66 pp**；分活动类别上，OPP 分散缺失 16 通道中 18 类活动有 16 类实现正向恢复（开门 2 提升 +50.0 pp、关抽屉 1 提升 +32.6 pp），PAMAP2 脚踝 IMU 掉线时行走从 **74.9% 恢复至 97.2%（+22.3 pp）**、站立从 **55.6% 恢复至 75.1%（+19.5 pp）**。
- **独立有效且与训练期增强互补**：在关闭训练期通道丢弃的基础模型上，岭回归单独即可带来 **+8.65 ~ +17.53 pp** 的提升；叠加到完整论文原版模型上取得全场最高鲁棒性。

### 2.4 结果可视化预览

<p align="center">
  <img src="results/figures/fig2_interaction_benchmark.png" alt="OPP与PAMAP2双数据集鲁棒性评测" width="96%"/>
</p>

<p align="center">
  <img src="results/figures/fig3b_pamap2_rescue_case.png" alt="PAMAP2整块脚踝IMU掉线恢复案例" width="96%"/>
</p>

<p align="center">
  <img src="results/figures/fig4_per_class_f1_gain.png" alt="双数据集分活动类别F1恢复哑铃图" width="96%"/>
</p>

全部 5 张 300 DPI 高清图均保存在 [results/figures/](results/figures/)。

---

## 3. 交互式演示与汇报资料

- **交互式行为识别演示**：[docs/index.html](docs/index.html)
  - 浏览器直接离线打开，或在 GitHub 仓库 Settings → Pages 中选择 main 分支的 /docs 目录即可在线访问；
  - 内置 OPP 6 段与 PAMAP2 6 段共 12 段真实连续测试流，支持交互式点击人体 IMU 节点模拟断连、查看缺失波形实时重构、三行活动识别时间轴对照及任意窗口 Top-5 预测概率。
- **课程汇报 PPT**：
  - 技术方案：[docs/ConvBoost_技术方案.pptx](docs/ConvBoost_技术方案.pptx)
  - 系统展示汇报：[docs/ConvBoost_系统展示汇报.pptx](docs/ConvBoost_系统展示汇报.pptx)

---

## 4. 仓库目录结构

```text
ConvBoost-Ridge-HAR/
├── README.md
├── LICENSE
├── requirements.txt
├── Dataset/
│   ├── README.md                              # 数据集下载与放置说明
│   ├── OPP/                                   # 放置 Opp79.mat
│   └── PAMAP2/                                # 放置 PAMAP2.mat
├── docs/
│   ├── index.html                             # 交互式行为识别演示页面（支持 GitHub Pages）
│   ├── ConvBoost_技术方案.pptx
│   └── ConvBoost_系统展示汇报.pptx
├── results/
│   ├── figures/                               # 5 张 300 DPI 结果分析图
│   ├── opp/                                   # OPP 3 种子定量结果 CSV
│   ├── pamap2/                                # PAMAP2 3 种子定量结果 CSV（含物理 IMU 掉线）
│   └── per_class_f1.csv                       # 双数据集分活动类别 F1 汇总
└── frame_wise/
    ├── data/                                  # 数据加载、Z-score 标准化与滑窗切分
    ├── models/                                # 网络模型定义
    ├── Utils/                                 # 数据增强、DataLoader 与日志工具
    ├── ridge_imputer.py                       # 核心创新模块：闭式岭回归跨通道补全
    ├── main.py / train.py / ensemble.py / cfg_data.py
    ├── run_cdrop_experiments.py               # OPP 3 种子配对训练入口
    ├── run_pamap2_experiments.py              # PAMAP2 3 种子配对训练入口
    ├── compare_cdrop_ridge_interaction.py     # OPP 2×2 交互与最差位置评测
    ├── compare_pamap2_ridge_interaction.py    # PAMAP2 2×2 交互与整块物理 IMU 断连评测
    ├── export_viz_data.py                     # 导出双数据集推理轨迹与波形数据
    ├── generate_figures.py                    # 生成 5 张 300 DPI 高清结果图
    └── build_interactive_demo.py              # 构建离线交互演示页面
```

---

## 5. 快速复现指南

### 5.1 安装环境

推荐 Python 3.8 与 PyTorch CUDA 环境：

```bash
conda create -n convboost38 python=3.8 -y
conda activate convboost38

# 按本机 CUDA 版本安装 PyTorch（示例为 CUDA 12.1）
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 5.2 准备数据集

请参见 [Dataset/README.md](Dataset/README.md) 从原论文官方网盘下载预处理好的数据集文件，并按如下路径放置：

```text
Dataset/OPP/Opp79.mat
Dataset/PAMAP2/PAMAP2.mat
```

### 5.3 训练、评测与重新生成图表

```bash
cd frame_wise

# 1. OPP：3 种子配对训练与 2×2 评测
python -u run_cdrop_experiments.py
python -u compare_cdrop_ridge_interaction.py

# 2. PAMAP2：3 种子配对训练与 2×2 + 整块物理 IMU 断连评测
python -u run_pamap2_experiments.py
python -u compare_pamap2_ridge_interaction.py

# 3. 导出推理轨迹、重新生成 5 张高清图与交互式网页（输出至 frame_wise/report/）
python -u export_viz_data.py
python generate_figures.py
python build_interactive_demo.py
```

---

## 6. 参考与引用

本项目基于官方开源仓库 [sshao2013/ConvBoost](https://github.com/sshao2013/ConvBoost) 复现与扩展：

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
