# 当代人工智能作业三：图像分类（CIFAR-10）

姓名：谢之恒  
学号：10245501428  
代码仓库：https://github.com/X-Ethan/ai-experiment1-text-classification/tree/exp3

本项目在 CIFAR-10 上实现带通道注意力（SE）的自定义 CNN，并与无数据增强对照、以及 MobileNetV2 预训练微调进行比较。训练使用 AdamW、余弦学习率调度、标签平滑和早停；评估给出测试集总体/每类准确率、混淆矩阵、误分类样例和 Grad-CAM。

## 三个实验

1. **secnn_aug**（主模型）：自定义 SE-CNN，使用 RandomCrop、水平翻转、ColorJitter 和 RandomErasing，最多 30 个 epoch，早停耐心值 7。
2. **secnn_noaug**（对照）：同一 SE-CNN 架构与优化设置，关闭数据增强，用于衡量增强对过拟合和测试准确率的影响。
3. **mobilenet**（加分对照）：ImageNet 预训练 MobileNetV2 微调，将首层卷积步长改为 1 以适应 32×32 输入，分类头改为 10 类，学习率 3×10⁻⁴，最多 8 个 epoch，早停耐心值 3。

一键依次训练三个实验并做最终评估：

```bash
bash run_all.sh
```

或使用下面的 `python main.py --experiment all ...` 命令。

## 环境

建议 Python 3.10+。安装依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 含 `torch`、`torchvision`、`matplotlib`、`scikit-learn`、`pillow`、`numpy`。若需 CPU 版 PyTorch：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib scikit-learn pillow numpy
```

CIFAR-10 会在首次运行时自动下载到 `CIFAR_DATA`（默认 `/workspace/data/cifar10`，可改为本地目录）：

```bash
export CIFAR_DATA=./data
```

## 已保存的权重

`checkpoints/` 中提供训练得到的最佳权重（约数 MB）。若权重存在，直接运行评估即可复现报告中的图表和指标，不必重新训练。

## 评估（默认，有权重时）

```bash
python main.py --eval-only --experiment all
```

将读取 `checkpoints/*_best.pt`，在官方测试集上计算准确率，并在 `figures/` 中重新生成训练曲线、混淆矩阵、各类准确率、误分类样例和 Grad-CAM。综合指标写入 `results/summary.json`。

只评估某一个模型：

```bash
python main.py --eval-only --experiment secnn_aug
python main.py --eval-only --experiment secnn_noaug
python main.py --eval-only --experiment mobilenet
```

若某个模型的权重不存在且未加 `--eval-only`，则会自动开始训练。

## 训练

固定随机种子 `2026`。默认将官方训练集按 9:1 划分为训练/验证（45000/5000），在 10000 张官方测试集上报告最终准确率。

```bash
# 训练全部实验：SE-CNN（含增强）、SE-CNN（无增强）、MobileNetV2 微调
python main.py --experiment all --epochs 30 --patience 7 --mnet-epochs 8 --mnet-patience 3

# 只训练主模型
python main.py --experiment secnn_aug --epochs 30 --patience 7

# 训练中断后从 last checkpoint 继续
python main.py --experiment secnn_aug --resume --epochs 30
```

主要超参数（也可用命令行修改）：

- 优化器：AdamW（lr=1e-3，MobileNetV2 用 3e-4；weight_decay=5e-4）
- 损失：交叉熵 + 标签平滑 0.1
- 调度：余弦退火；验证集准确率连续 7 轮不提升则早停（MobileNetV2 为 3 轮）
- 增强：RandomCrop、RandomHorizontalFlip、ColorJitter、RandomErasing
- 批大小：128（CPU 环境建议 `num_workers=2`）

## 输出说明

- `checkpoints/{name}_best.pt`：验证集准确率最高的权重
- `results/{name}_history.json`、`results/{name}_metrics.json`、`results/summary.json`
- `figures/`：曲线、混淆矩阵、各类准确率、误分类样例、Grad-CAM 以及对照曲线 `compare_curves.png`

运行 `python main.py --eval-only --experiment all` 后，终端会打印各模型的测试总体准确率与每类准确率，数值应与 `results/summary.json` 及实验报告一致。
