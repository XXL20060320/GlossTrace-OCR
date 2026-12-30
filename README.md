# 注溯 GlossTrace-OCR（0.96B 消费级端侧古籍竖排 OCR）

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![ModelScope](https://img.shields.io/badge/ModelScope-%E9%AD%94%E6%90%AD%E5%9B%BD%E5%86%85%E6%BB%A1%E9%80%9F-624AFF.svg)](https://modelscope.cn/models/snowfallingQWQ/GlossTrace-V4.1-Champion-0.9B)
[![Release](https://img.shields.io/badge/Release-v2.0.0-C15B43.svg)](https://github.com/qikasnowman/GlossTrace-OCR/releases/tag/v2.0.0)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)]()

**注溯（GlossTrace-OCR）** 是一款面向古籍整理、文献校勘与数字人文研究的**轻量化、纯单模型端侧古籍竖排 OCR 引擎**（参数量 `0.96B`，BF16 独立权重 `1.69 GiB`）：

- **消费级硬件友好**：本地加载仅需 **`1.70 GB` 显存**，整页推理峰值 **`~2.04 GB` VRAM**，4GB/6GB/8GB 笔记本显卡即可流畅运行。
- **跨平台开箱即用**：自动适配 **Windows / Linux（NVIDIA CUDA BF16 / 老卡 FP16 自动回退）**、**macOS Apple Silicon（M1–M4 MPS 加速）** 与 **纯 CPU**；原生 PyTorch + HuggingFace `transformers` 格式（`trust_remote_code=False`），**无需安装飞桨（PaddlePaddle）或 OpenMMLab/mmcv**。
- **古籍实战鲁棒**：自动处理手机竖拍 EXIF 旋转、16 位博物馆 TIFF、CMYK/透明 PNG、暗角透印与超大密排页 3 条防截断兜底；完整保留生僻 CJK Ext-A/B 异体字与 `○` 版式符号。
- **双通道零门槛自动下载**：支持 **魔搭社区（ModelScope，国内免翻墙满速直下）** 与 **GitHub Release v1.0.0** 自动拉取缓存，第二次起完全离线秒开。

> **预告**：配套的可视化「古籍乌丝栏与三层版面精校工作台 + 大体积古籍 PDF 流式校读」将于 `v1.1` 合入本仓库。

---

## 核心基准实测（74 页冻结同口径）

| 冻结测试集（总字数） | **`GlossTrace-V4.1` (0.96B)**<br/>1.81 GB 单模型 | **`HunyuanOCR` (1B)**<br/>腾讯混元开源 | **`TongGuOCR` (5/5 完整体)**<br/>4.85 GB + 检测器 |
| :--- | :---: | :---: | :---: |
| **`holdout10` 杜诗精校 10 页**（2,728 字） | **2.09%**（Unihan 1.14%） | — | 3.19%（Unihan **0.99%**） |
| **`MTH20` 大藏经 20 页**（6,154 字） | 4.06%（Unihan 3.51%） | **2.84%** | 2.97%（Unihan **2.62%**） |
| **`test14` 杜诗夹注难页 14 页**（3,729 字） | **6.03%**（Unihan **5.42%**） | — | 7.94%（Unihan 5.44%） |
| **`Normal26` 未见明清 26 部**（5,852 字） | **8.82%**（Unihan **7.62%**） | 11.69% | 12.15%（Unihan 9.60%） |

> 注：另含 4 页 53%–100% 极端异常页的全量 30 本（`Full30`）口径：GlossTrace `18.10%` vs TongGuOCR `21.66%`（Unihan `16.90%` vs `19.22%`）。

![四大核心基准哑铃图](assets/fig1_benchmarks_dumbbell.png)

![跨体裁未见明清刻本单书三模型哑铃图](assets/fig2_unseen_books_dumbbell.png)

![端侧部署效率帕累托前沿图](assets/fig3_pareto_efficiency.png)

---

## 快速开始（3 步出字）

### 1. 克隆并安装依赖

- **Windows（推荐 CUDA 显卡，RTX 50 系需 `cu128+`）**：直接双击运行 `scripts/install_windows.bat`，或手动执行：
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install -r requirements.txt
  ```
- **macOS（M1/M2/M3/M4 自动启用 MPS 加速） / Linux**：
  ```bash
  bash scripts/install_mac_linux.sh
  ```

### 2. 一键环境自检

```bash
python cli.py --doctor
```

### 3. 运行识别（首次运行自动从 GitHub Release v1.0.0 下载权重）

```bash
# 识别单张古籍书影
python cli.py page.jpg

# 识别整个文件夹并导出 TXT
python cli.py ./book_scans/ --out result.txt

# 识别大型多页古籍 PDF（指定 1-10 页）
python cli.py ancient_book.pdf --pages 1-10 --out book.txt

# 输出简体阅览版 + 逐字置信度 JSON
python cli.py page.jpg --simplified --format json --out page.json

# 如已手动下载权重，可直接指定本地目录完全离线运行
python cli.py page.jpg --model ./models/GlossTrace-V4.1-Champion-0.9B
```

---

## 手动下载模型权重

- **魔搭社区 ModelScope（推荐国内用户，免翻墙满速直下）**：  
  https://modelscope.cn/models/snowfallingQWQ/GlossTrace-V4.1-Champion-0.9B
  ```bash
  pip install modelscope
  modelscope download --model snowfallingQWQ/GlossTrace-V4.1-Champion-0.9B
  # 或直接让 cli.py 优先走魔搭源：
  python cli.py page.jpg --hub modelscope
  ```
- **GitHub Release（v1.0.0，含分卷权重与 SHA256 清单，支持断点续下）**：  
  https://github.com/qikasnowman/GlossTrace-OCR/releases/tag/v1.0.0
- 推荐直接运行 `python cli.py page.jpg`，程序在 `auto` 模式下会优先走魔搭国内源（若已安装 `modelscope`），否则自动拉取 GitHub Release 分卷、校验 SHA256 并拼合解压至 `~/.cache/glosstrace/GlossTrace-V4.1-Champion-0.9B`。
- 如需手动合并解压：从 Release 页面下载全部 **19 个等大分卷**（`.001–.018` 均为 `95 MiB`，`.019` 为 `19.5 MiB`）至同一目录后，可直接用 **7-Zip / WinRAR 打开 `.001` 解压**，也可先合并再解压：
  - **Windows（CMD）**：`copy /b GlossTrace-V4.1-Champion-0.9B.zip.* model.zip`
  - **macOS / Linux**：`cat GlossTrace-V4.1-Champion-0.9B.zip.* > model.zip && unzip model.zip`
  - 解压至 `./models/GlossTrace-V4.1-Champion-0.9B` 即可完全离线加载。
- 原生 `transformers` 15 行调用示例见 [examples/transformers_quickstart.py](examples/transformers_quickstart.py)，模型卡见 [MODEL_CARD.md](MODEL_CARD.md)。

---

## 进阶：Linux 高吞吐批量推理（可选 `vLLM`）

默认 `cli.py` 使用原生 `transformers`（支持 Windows / macOS / Linux，2 GB 显存即可运行），**不需要安装 `vLLM`**。  
如果你有 **Linux + NVIDIA 显卡**，且需要离线批量处理成百上千页古籍，可以**不改任何权重**直接切换至 `vLLM` 批量推理：

| 方案 | 适用环境 | 依赖文件 | 74 页实测速度 | 适用场景 |
| :--- | :--- | :--- | :---: | :--- |
| **默认：`transformers`** | Win / Mac / Linux | `requirements.txt` | `230.79 s`（`0.32 页/秒`） | 日常单页 / 笔记本精校 / 逐字置信度 |
| **进阶：`vLLM`（可选）** | Linux + NVIDIA CUDA | `requirements-vllm.txt` | **`7.11 s`（`10.41 页/秒`，提速 `32.46×`）** | 图书馆 / 实验室大批量离线 OCR |

> **独立复测结果**（`Linux · NVIDIA RTX 6000D (85 GB) · vLLM 0.36.0 · BF16`，冻结 74 页 / 19,357 字）：  
> 总错字 **`1,765` vs `1,765`（净差 `0` 错，`0.00 pp` 零退化）**，两边均 **74/74 正常 EOS**，`61/74` 页逐字完全一致。  
> 感谢社区贡献者 `@chaosconst`（[Issue #1](https://github.com/qikasnowman/GlossTrace-OCR/issues/1)）率先验证并分享了 `vLLM` 离线批处理思路与参考参数（L40S 实测 `9.8–9.9 页/秒`）。

![transformers 与 vLLM 离线批量速度基准对比](assets/fig4_vllm_speed_benchmark.png)

```bash
# 仅在 Linux + NVIDIA CUDA 环境按需安装，完全不影响默认依赖
pip install -r requirements-vllm.txt
python examples/vllm_batch.py ./book_scans/ --model ./models/GlossTrace-V4.1-Champion-0.9B --out batch.jsonl
```

---

## 可选外挂：v2.0 原生 1:1 带坐标模式（`--bbox`）与双层 PDF

默认 `cli.py` 与 `GlossTraceOCR` 保持纯整页 OCR（**不需要安装 `peft`、不下载定位 LoRA、零降速、零漂移**）。  
如果你需要导出**每一行与物理坐标严格 1:1 绑定**的结果来制作**双层可检索 PDF**或图文对照校读，可按需启用 **`v2.0` 原生 `<|LOC_k|>` Grounding LoRA**（已取代旧版 `v1.1` 外部 YOLO 旁路）：

- **单次前向原生 1:1 绑定**：复用底座词表内置的 1001 个离散坐标 token（`<|LOC_0|>`–`<|LOC_1000|>`，每行仅 4 token），同一次前向直接输出 `[框] + 对应文字`，**彻底消灭外部检测器与文本序列硬配对导致的短行错位**。
- **零外部检测框架**：不需要安装 `ultralytics` / YOLO / OpenCV / mmcv / 飞桨；只需轻量 `peft` + `141 MB` 可选 LoRA 插件（`OCR:` 纯文本仍走原版 `V4.1` 零漂移）。
- **74 页冻结考场 1MP 实测**：
  - `MTH20`（含 75 行 / 128 行超密大藏经页）：`CER = 4.37%`，原生几何 **`F1@0.5 = 97.50%`**（`mIoU 89.27%`），**图文 1:1 严格绑定率 `85.62%`**（75 行密页 `F1 = 100.0%`，128 行超密页 `CER = 7.33%`）。
  - `Normal26`（26 部未见明清刻本）：**`CER = 9.66%`**（优于 `HunyuanOCR 11.69%` 与 `TongGuOCR 12.15%`）；`holdout10` `3.64%`（`Y045L` 达 `1.44%`）。

```bash
# 1. 按需安装轻量 Grounding 依赖（不影响默认 requirements.txt）
pip install -r requirements-grounding.txt

# 2. 加上 --bbox 即可单次前向输出原生 1:1 绑定的行坐标与文字，并同时输出逐字置信度与疑难字标记
#    （chars 带 line_index，每行带 char_start/char_end；--no-char-details 可关）
#    首次自动下载 LoRA：--hub auto 已装 modelscope 时优先走魔搭子目录 grounding_lora_v2/，
#    否则走 GitHub Release v2.0.0（带进度输出与断点续传）
python cli.py ./book_scans/ --bbox --format jsonl --out book_bbox.jsonl

# 3. 一键导出无错位双层可检索 PDF（需额外安装 pymupdf）
python examples/export_searchable_pdf.py book_bbox.jsonl ./book_scans/ --out searchable_book.pdf
```

- **Release `v2.0.0` Grounding LoRA 附件**：https://github.com/qikasnowman/GlossTrace-OCR/releases/tag/v2.0.0

---

## 致谢与协议

- 本模型基于开源的 **PaddleOCR-VL**（Apache-2.0）进行古籍竖排专项微调与权重融合。
- 本仓库代码与模型权重均采用 **Apache License 2.0** 协议开源。
