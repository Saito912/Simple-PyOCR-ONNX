# PaddleOCR-ONNX: 轻量级 OCR 推理工具

![GitHub stars](https://img.shields.io/github/stars/your-username/your-repo-name.svg?style=social&label=Star)
![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)

一个基于 **ONNX Runtime** 的轻量级、高性能 PaddleOCR Python 推理项目。无需安装庞大的深度学习框架，即可在 CPU 上快速实现文本检测与识别。

## ✨ 项目特性 (Features)

*   **轻量高效**: 核心推理基于 `ONNX Runtime`，无庞大的框架依赖。
*   **模型支持**: 内置支持 PP-OCRv4 和 PP-OCRv5 的移动端优化模型。
*   **简单易用**: 提供简洁的命令行接口，仅需一行命令即可完成图片 OCR。
*   **高度灵活**: 代码结构清晰，易于集成到你自己的项目中进行二次开发。
*   **可视化**: 支持将检测框和识别结果可视化，并保存为图片。

## 🚀 快速开始 (Quick Start)

通过 `src/main.py` 脚本即可快速开始。

### 基本用法

最简单的用法是指定一张图片路径，程序会自动进行文本检测和识别。

```bash
python src/main.py --image_path sample_images/demo.jpg
```

### 可视化结果

如果你想直观地看到识别结果，可以添加 `--visualize` 参数。结果图片将默认保存在 `output/` 目录下。

```bash
python src/main.py --image_path sample_images/demo.jpg --visualize
```


### 命令行参数

脚本支持丰富的命令行参数以实现灵活控制：

| 参数               | 说明                                             | 默认值                             |
| ------------------ | ------------------------------------------------ | ---------------------------------- |
| `--image_path`     | **(必需)** 输入图片的路径。                      | -                                  |
| `--det_model_path` | 指定检测模型的 ONNX 文件路径。                   | `models/ppocrv4_mobile_det.onnx`   |
| `--rec_model_path` | 指定识别模型的 ONNX 文件路径。                   | `models/ppocrv4_mobile_rec.onnx`   |
| `--visualize`      | 是否生成并保存带有结果的可视化图片。             | `False` (不启用)                   |
| `--output_path`    | 可视化结果图片的保存路径。                       | `output/result.jpg`                |


## ⚡ 性能基准测试 (Benchmark)

我们使用 `benchmark.py` 脚本在以下环境中对检测模型进行了性能测试。该脚本通过多次迭代运行模型（预热后）来测量纯推理延迟。

*   **CPU**: Intel Core i7-14650HX
*   **ONNX Runtime Provider**: CPUExecutionProvider
*   **测试输入形状**: `(256, 3, 352, 96)`

### PP-OCRv5 Mobile Detection Model

| 指标 (Metric)          | 结果 (Result)       |
| ---------------------- | ------------------- |
| **平均延迟 (Avg Latency)** | **1142.98 ms**      |
| 中位延迟 (Median)      | 1140.49 ms      |
| 吞吐率 (Throughput)    | ~0.87 FPS         |

### PP-OCRv4 Mobile Detection Model

| 指标 (Metric)          | 结果 (Result)       |
| ---------------------- | ------------------- |
| **平均延迟 (Avg Latency)** | **882.01 ms**       |
| 中位延迟 (Median)      | 879.56 ms       |
| 吞吐率 (Throughput)    | ~1.13 FPS         |

> **结论**: 在此测试条件下，**PP-OCRv4 Mobile 模型** 展现出更快的推理速度。你可以根据自己对精度和速度的需求，通过 `--det_model_path` 参数选择不同的检测模型。

你可以使用以下命令复现此测试：
```bash
# 测试 v5 模型
python benchmark.py --model_path models/ppocrv5_mobile_det.onnx --shape 256 3 352 96

# 测试 v4 模型
python benchmark.py --model_path models/ppocrv4_mobile_det.onnx --shape 256 3 352 96
```
