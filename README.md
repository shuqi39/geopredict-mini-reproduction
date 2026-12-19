# GeoPredict-mini：预测式 3D Gaussian 几何作为训练时监督的极简复现

> 对 CVPR 2026 论文 **GeoPredict** 核心机制的**概念级复现**：在一个完全可控的合成 3D 场景里，验证「预测式 3D Gaussian 几何作为训练时深度监督，能否提升操作关键点轨迹预测」。  
> 复现重点不是刷出论文级指标，而是把机制、公平对比和失效边界讲清楚。

<p align="center">
  <img src="fig_bar.png" alt="Test error by scene type" width="48%" />
  <img src="fig_traj_3d.png" alt="Trajectory prediction in occluded scene" width="48%" />
</p>

## 结果速览

- **任务**：给定 RGB 观测 + 机械臂末端前 3 个关键点，预测未来 5 个 3D 关键点轨迹。
- **对比**：Baseline（编码器 + 轨迹头）vs. Ours（多一个几何 token 分支，训练时受 3DGS 渲染深度监督；推理时不调用深度解码器）。
- **结论**：整体提升 **+1.4%**，提升集中在**遮挡（几何密集）子集 +2.5%**，无遮挡子集持平（0.0%）；Ours 在多个指标上方差更小；几何分支确实学到了 3DGS 深度（深度 L1 = 0.3381）。提升是**温和的**，与论文「几何密集场景更有效」的方向一致，但本实验规模小、场景合成，不能外推为论文级复现。

| 指标（3D 轨迹 L1，越低越好） | Baseline | Ours | 相对提升 |
|---|---:|---:|---:|
| Test 轨迹 L1（全部） | 0.0462 ± 0.0101 | **0.0455 ± 0.0078** | **+1.4%** |
| Test 终点 / 抓取点 L1 | 0.0786 ± 0.0157 | **0.0778 ± 0.0111** | **+1.0%** |
| 遮挡子集轨迹 L1（几何密集） | 0.0472 ± 0.0094 | **0.0460 ± 0.0085** | **+2.5%** |
| 无遮挡子集轨迹 L1 | 0.0449 ± 0.0111 | 0.0449 ± 0.0077 | 0.0% |
| Ours 几何分支深度重建 L1（仅训练期） | — | 0.3381 ± 0.0097 | 机制有效 |

> 数值为 8 个随机种子（0–7）的均值 ± 标准差；原始数值见 [`metrics.json`](metrics.json)。

## 为什么做这个复现

原论文 [GeoPredict: Leveraging Predictive Kinematics and 3D Gaussian Geometry for Precise VLA Manipulation](https://openaccess.thecvf.com/content/CVPR2026/html/Qian_GeoPredict_Leveraging_Predictive_Kinematics_and_3D_Gaussian_Geometry_for_Precise_CVPR_2026_paper.html)（CVPR 2026，arXiv:2512.16811）提出：用未来 3D 关键点轨迹与未来 3D Gaussian 工作空间几何作为**训练时**监督，推理时只需轻量 query token，不执行 3D 解码。

原论文依赖 π0 VLA 骨干、RoboCasa / LIBERO 大规模数据与真实机器人。在 **RTX 4060 8GB、无真机、无原数据集** 的课程条件下，我们做了一个「迷你版」：

- 用 3D Gaussian 点集表示「目标球 + 可选遮挡块」，并 splat 渲染出 RGB / 深度；
- 用轻量 CNN + MLP 作为轨迹预测器；
- 保持两模型输入完全一致、推理路径一致，只改变训练时是否存在几何 token 监督；
- 用统一、不带权的 L1 误差在严格隔离的测试场景上评测。

这对应论文的核心命题：**几何预测不是推理时的额外模块，而是训练时的表示学习信号。**

## 方法

```
训练期（Ours）：
  RGB + 历史关键点 → 编码器 → h → 轻量 token g → 轨迹头 → 未来 5 个 3D 关键点
                                      └→ 深度解码器 → 16×16 深度图 ← 3DGS 渲染 GT 深度

推理期（Baseline 与 Ours 相同）：
  RGB + 历史关键点 → 编码器 → h → 轻量 token g → 轨迹头 → 未来关键点
  （不运行深度解码器，不渲染 3DGS）
```

**场景与数据**

- 3D 场景：目标球由 18 个 3D Gaussian 组成；50% 场景增加 36 个 Gaussian 的实心遮挡块，挡住目标中心，迫使模型利用几何上下文定位抓取点。
- 观测：64×64 RGB，高斯噪声 σ = 0.15；深度监督为 3DGS 渲染深度下采样到 16×16。
- 轨迹：从随机起点到抓取点的二次 Bézier 曲线，共 8 个时刻；前 3 个为历史输入，后 5 个为预测目标。
- 数据：200 个训练场景 / 120 个测试场景，按种子独立生成，**严格隔离**。
- 训练：Adam，lr = 1e-3，batch = 64，100 epochs，几何监督权重 λ_geo = 0.2，几何 token 维度 32。
- 评测：8 个随机种子；报告均值 ± 标准差；统一使用不带权的 3D 轨迹 L1。

**公平性设计**

1. 两模型输入完全相同（RGB + 历史关键点），不输入遮挡标签或真实深度。
2. 两模型推理路径相同：几何深度解码器只在训练时调用；推理时不执行 3D 解码。
3. 评测指标统一为不带权 L1，不直接比较带权训练 loss。
4. 训练 / 测试场景分开生成，固定随机种子，多种子统计。
5. 深度监督来自 3DGS 渲染的 GT 深度，而非模型自己生成的伪标签。

更多实验动机与展示口径见 [docs/experiment-notes.md](docs/experiment-notes.md)，完整课程展示见 [PDF](docs/GeoPredict_PPT_zh_filled.pdf) / [PPTX](docs/GeoPredict_PPT_zh_filled.pptx)。

## 仓库结构

```text
.
├── geopredict_mini.py          # 主实验：场景/3DGS 渲染、模型、训练、评测、作图
├── experiments/                # 早期超参探索脚本（不参与最终结果）
│   ├── sweep.py … sweep4.py
│   └── README.md
├── metrics.json                # 8 种子聚合结果（主实验输出）
├── fig_bar.png                 # 整体 / 遮挡 / 无遮挡误差柱状图
├── fig_loss.png                # 训练轨迹 L1 曲线（最后一个种子）
├── fig_depth_3dgs.png          # 3DGS RGB / GT 深度 / 预测深度
├── fig_traj_3d.png             # 遮挡场景 3D 轨迹对比
├── docs/
│   ├── experiment-notes.md     # 实验部分说明稿
│   ├── GeoPredict_PPT_zh_filled.pdf
│   └── GeoPredict_PPT_zh_filled.pptx
├── requirements.txt
└── NOTICE.md
```

## 快速开始

环境：Python 3.10+；CPU 可运行（GPU 可选）。本仓库验证环境为 Python 3.13.9、PyTorch 2.14.0+cu126、NumPy 2.4.6、Matplotlib 3.10.6。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt

# 复现主实验（8 个种子 × 100 epochs，按机器性能可能需要几分钟到几十分钟）
python geopredict_mini.py
```

运行后会在**当前工作目录**重新生成 `metrics.json` 与四张 `fig_*.png`；仓库中已归档一份结果。建议在仓库根目录运行。

快速验证代码可跑（只训练 2 个 epoch，不写入结果文件）：

```bash
python -c "import geopredict_mini as gp; gp.N_TRAIN=24; gp.N_TEST=12; gp.EPOCHS=2; gp.BATCH=12; gp.VERBOSE=False; r=gp.train_one(0); print({k: round(r[k], 4) for k in ['base_all','ours_all','base_occ','ours_occ','base_clr','ours_clr','ours_depth_err']})"
```

早期超参探索（`NOISE`、`GEO_W`、`N_TRAIN` 的扫描）见 [experiments/README.md](experiments/README.md)。这些扫描只用于选择最终配置，**不参与**上表汇报。

## 结果解读

1. **提升集中在几何密集场景**：遮挡子集 +2.5%，无遮挡子集 0.0%。这与论文「especially in geometry-intensive scenarios」的结论方向一致：当目标被遮挡、必须依赖空间上下文时，几何监督更有价值。
2. **提升幅度温和**：整体只有 +1.4%，且标准差与均值同量级。不能据此宣称「显著优于基线」；更准确的说法是「方向一致、方差更小、机制可复现」。
3. **几何分支确实学到了一部分深度**：深度重建 L1 = 0.3381，说明几何 token 不是空分支；但它仍远非精确的 3DGS 重建。
4. **推理不执行 3D 解码**：Ours 推理时只走共享编码器 + token + 轨迹头；几何分支只作为训练期正则。注意 Ours 仍保留未使用的深度解码器参数，且在线仍处理额外的 token，因此不是「零额外计算」。

## 局限

- **概念级、合成、小规模**：64×64 场景、球 + 方块遮挡、200/120 个场景；不是 RoboCasa / LIBERO，也没有真机。
- **不是完整 GeoPredict**：没有 π0 VLA、语言指令、多视角输入、动作生成、真实 3DGS 优化与可微光栅化；这里的 3DGS 渲染是简化的 splatting。
- **单数据集、单任务**：只验证关键点轨迹预测；未验证下游动作成功率。
- **结果温和**：整体 +1.4%，不足以宣称统计显著；本仓库只报告已跑出的 8 种子结果，没有选择性汇报。
- **无 checkpoint / 无官方代码**：仓库只包含迷你复现代码与结果，不包含论文官方实现或权重；不保证与论文数值对齐。
- **展示材料中的论文图**：PPT/PDF 中引用的论文图、表格与文字归原作者所有，仅用于课程学习与说明。

## 团队与分工

- 课程小组展示：**严之含、杨涛、任鸿睿**（论文解读、实验复现、展示与讲稿）。
- 本仓库整理自小组展示中的**实验复现部分**；迷你实验代码、运行与结果分析由 **任鸿睿** 完成（对应展示稿中的「实验复现」部分）。
- 论文与原始图表版权归 GeoPredict 作者所有；如后续使用请引用原论文。

## 引用

```bibtex
@InProceedings{Qian_2026_CVPR,
  author    = {Qian, Jingjing and Han, Boyao and Shi, Chen and Xiao, Lei and Yang, Long and Shi, Shaoshuai and Jiang, Li},
  title     = {GeoPredict: Leveraging Predictive Kinematics and 3D Gaussian Geometry for Precise VLA Manipulation},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month     = {June},
  year      = {2026},
  pages     = {13529--13539}
}
```

- CVPR 2026 Open Access: <https://openaccess.thecvf.com/content/CVPR2026/html/Qian_GeoPredict_Leveraging_Predictive_Kinematics_and_3D_Gaussian_Geometry_for_Precise_CVPR_2026_paper.html>
- arXiv: <https://arxiv.org/abs/2512.16811>

## 许可与致谢

- 本仓库中的迷你复现代码、实验说明与结果图由任鸿睿编写/生成，供学习、研究与非商业展示使用；如需再分发或商用，请先联系作者。
- GeoPredict 论文、论文中的图表与引用文字归原作者所有；课程 PPT 仅用于学术展示与说明，不构成对原论文内容的再授权。
- 感谢课程小组同学在论文解读与展示上的合作。

详见 [NOTICE.md](NOTICE.md)。
