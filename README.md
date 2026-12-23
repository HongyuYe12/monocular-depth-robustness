# Robust Monocular Depth Estimation Under Image Corruptions

图像退化条件下的单目深度估计鲁棒性评测工具。项目生成可复现的图像扰动，比较 Depth Anything V2 与 MiDaS/DPT，并支持有真实深度标注的准确率评测和无标注数据上的预测稳定性分析。

深度引导主体选择与自动对焦作为下游应用保留在同一代码库中。

项目边界见 [PROJECT_BOUNDARIES.md](PROJECT_BOUNDARIES.md)：公开模型、数据和标准指标直接使用并引用；统一实验系统、自适应融合、可靠性评分、消融实验和结果分析由本项目完成。主要论文与仓库见 [REFERENCES.md](REFERENCES.md)。

> 模型默认输出相对深度，不能直接解释为真实距离。无真实深度标注时，稳定性指标只能衡量预测在扰动前后的变化，不能证明预测更准确。

## 主要功能

- 低照度、噪声、运动模糊、JPEG 压缩、降采样和高光/阴影剪切
- 固定随机种子和输入清单的可复现实验
- Depth Anything V2 与 MiDaS/DPT 统一推理接口
- AbsRel、RMSE、δ1 和深度边缘 F1 等有标注指标
- Spearman、像素对顺序一致率、仿射 NRMSE 和边缘稳定性指标
- 多模型、分场景汇总与退化强度曲线
- 深度引导主体排序、焦点区间估计和验证帧微调

## 安装

项目支持 Python 3.10–3.12：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

首次推理会从 Hugging Face 下载模型权重。RAW 图像和交互式 Demo 的依赖按需安装：

```powershell
pip install -e .[raw]
pip install -e .[demo]
```

## 无标注稳定性实验

将许可使用的 JPG、PNG 图像放入 `data/raw/`。可根据 `data/metadata.example.csv` 添加场景和来源标签。

```powershell
depth-wild-perturb `
  --input data/raw `
  --output outputs/dataset `
  --config configs/experiment.json `
  --metadata data/metadata.csv

depth-wild-infer `
  --manifest outputs/dataset/manifest.csv `
  --output outputs/predictions/depth-anything-v2

depth-wild-evaluate `
  --predictions outputs/predictions/depth-anything-v2/predictions.csv `
  --output outputs/analysis/depth-anything-v2

depth-wild-plot `
  --metrics outputs/analysis/depth-anything-v2/metrics.csv `
  --output outputs/analysis/depth-anything-v2/figures
```

批量推理保存原始 `.npy` 深度数组、可视化图和带耗时记录的 `predictions.csv`。定量分析使用原始数组，彩色预览仅用于检查结果。

### 稳定性指标

| 指标 | 含义 | 趋势 |
| --- | --- | --- |
| `spearman` | 像素相对深度排序相关性 | 越高越稳定 |
| `order_consistency` | 随机像素对前后关系一致率 | 越高越稳定 |
| `affine_nrmse` | 尺度与偏移对齐后的结构误差 | 越低越稳定 |
| `edge_f1` | 强深度边缘位置重合程度 | 越高越稳定 |

比较模型时，应使用同一个 manifest：

```powershell
depth-wild-infer --manifest outputs/dataset/manifest.csv --output outputs/predictions/midas --model Intel/dpt-hybrid-midas
depth-wild-evaluate --predictions outputs/predictions/midas/predictions.csv --output outputs/analysis/midas
depth-wild-compare `
  --metrics DepthAnythingV2=outputs/analysis/depth-anything-v2/metrics.csv `
  --metrics MiDaS=outputs/analysis/midas/metrics.csv `
  --output outputs/comparison
```

## Ground-truth 鲁棒性评测

标准评测使用 NYU Depth V2、KITTI 等带真实深度的数据。清单格式见 `data/ground_truth_manifest.example.csv` 和 `data/benchmark_predictions.example.csv`。

```powershell
depth-wild-corrupt --input data/benchmark-rgb --output outputs/corruptions --config configs/benchmark.json
depth-wild-benchmark --predictions data/benchmark_predictions.csv --config configs/benchmark.json --output outputs/benchmark
depth-wild-benchmark-plot --summary outputs/benchmark/summary.csv --output outputs/benchmark/figures
```

相对深度模型默认在逆深度空间进行逐图尺度与偏移对齐。比较结果时需保持数据划分、裁剪、对齐协议和输入分辨率一致。

### 一条命令运行完整实验

准备好 NYU Depth V2 或 KITTI 的本地文件后，复制示例清单并填写路径：

```powershell
Copy-Item data/ground_truth_manifest.example.csv data/ground_truth_manifest.csv
```

先使用 `--limit 1` 做冒烟测试：

```powershell
depth-wild-run `
  --ground-truth-manifest data/ground_truth_manifest.csv `
  --output outputs/research-smoke `
  --config configs/benchmark.json `
  --device cpu `
  --limit 1
```

确认无误后移除 `--limit`。该命令会自动完成：

```text
Ground Truth 数据清单
  → 六类退化与配置快照
  → Depth Anything V2 + MiDaS
  → 直接/增强/固定融合/翻转融合/自适应融合
  → AbsRel、RMSE、delta1、边缘 F1、运行时间
  → 性能下降、可靠性分组、对比曲线
```

每张输入需要三个模型前向过程（原图、增强图、翻转图）。默认每个场景有 19 个输入版本、两个模型，因此 CPU 完整实验会很慢，建议先用少量样本验证，再使用 GPU 或分批执行。

## 深度引导自动对焦

单帧分析结合主体检测、相对深度分布和背景分离程度，对候选主体排序并估计初始焦点区域：

```powershell
dsafe-analyze `
  --image path/to/frame.jpg `
  --output outputs/dsafe/example `
  --config configs/autofocus.json `
  --device cpu
```

输出包括主体标注图、深度数组、深度可视化和结构化焦点评估。焦点附近的验证帧可用于清晰度微调：

```powershell
dsafe-validate-focus `
  --frames focus-near.jpg focus-center.jpg focus-far.jpg `
  --positions -1 0 1 `
  --box 120,80,420,500 `
  --output outputs/dsafe/focus-validation.json
```

`near`、`mid`、`far` 和位置值均为相对焦点区域。连接真实相机前，需要针对机身和镜头标定位置映射。

主体选择消融实验比较包含与不包含深度特征的排序结果：

```powershell
dsafe-evaluate-selection `
  --scenes data/annotations/scene-*.json `
  --config configs/autofocus.json `
  --output outputs/dsafe/selection-ablation.json
```

## 初步结果

[`reports/preliminary`](reports/preliminary) 保存一组用于验证实验流程的结果，包含 6 张图像、4 类合成扰动和两个模型。该样本量不足以支持模型的普遍排名，仅用于检查数据、推理、评估和绘图流程是否连通。

## 测试与代码检查

```powershell
pip install -e .[dev]
pytest
ruff check .
```

测试无需下载模型，覆盖扰动确定性、尺寸保持、指标计算、预测融合、ground-truth 评测和主体选择。

## 实验规范

- 固定原始数据、扰动强度、随机种子和输入清单。
- 不根据结果临时删除失败样本；损坏文件应单独记录。
- 模型比较使用相同输入与评测协议。
- 报告样本数和分布统计，并检查代表性案例与失败案例。
- 区分“相对原预测更稳定”和“相对真实深度更准确”。
- 记录模型版本、依赖、硬件和运行环境。

## 已知限制

- 合成扰动不能覆盖真实成像链路中的全部退化。
- 逐图仿射对齐会忽略全局尺度和偏移变化。
- 边缘指标采用图像级分位数阈值，主要用于受控的模型内比较。
- 不同预训练模型可能存在训练数据重叠，跨模型结论需要谨慎解释。
- 初步报告每个条件只有 6 个样本，不代表完整基准结果。

## 参考资料

- Yang et al., **Depth Anything V2**, NeurIPS 2024 — [paper](https://arxiv.org/abs/2406.09414) · [code](https://github.com/DepthAnything/Depth-Anything-V2)
- Ranftl et al., **Towards Robust Monocular Depth Estimation**, TPAMI 2022 — [paper](https://arxiv.org/abs/1907.01341)
- [Hugging Face monocular depth estimation](https://huggingface.co/docs/transformers/tasks/monocular_depth_estimation)
- [KITTI Depth Prediction Benchmark](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction)
