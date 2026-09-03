# 深度学习学习笔记（PyTorch）

> 个人深度学习从零开始的学习记录，按学习顺序编号 `01` - `09`。
> 主题涵盖：PyTorch 基础 → 神经网络组件（激活/损失/优化/正则化）→ ANN 实战 → CNN → RNN。

## 目录结构与学习路线

| 目录 | 主题 | 核心内容 |
| --- | --- | --- |
| `01_PyTorch基础` | PyTorch 基础 | Tensor 创建 / 运算 / 形状操作、自动微分 |
| `02_激活函数` | 激活函数 | Sigmoid、Tanh、ReLU、Softmax 实现与对比 |
| `03_搭建神经网络` | 搭建网络 | `nn.Module`、层搭建、参数初始化、`forward` |
| `04_损失函数` | 损失函数 | 交叉熵（多分类/二分类）、MAE、MSE、Smooth L1 |
| `05_梯度下降学习率优化` | 优化器 | 动量 / AdaGrad / RMSprop / Adam、学习率衰减策略 |
| `06_正则化` | 正则化 | Dropout、批量归一化（BN） |
| `07_ANN案例_手机价格分类` | ANN 实战 | 20 特征手机价格分类：数据处理 + 全连接网络训练 |
| `08_CNN` | 卷积神经网络 | 卷积/池化层 API、CIFAR-10 图像分类案例 |
| `09_RNN` | 循环神经网络 | 词嵌入层、循环网络层 API、周杰伦歌词生成案例 |

## 各模块文件说明

- `01` 与 `03`、`06` 为 Jupyter Notebook（`.ipynb`），其余多为单文件 `.py` 代码笔记。
- `04_损失函数/README.md` 是损失函数总览笔记。
- `07`、`08`、`09` 下的案例均采用 `data/`（数据）+ `model/`（训练好的权重）+ 脚本 的结构。
- `08_CNN` 数据已解压保留在 `08_CNN/data/cifar-10-batches-py`，脚本运行时会检测到已存在，不会重复下载。

## 运行环境

- Python 3.14（Windows），CPU 版 PyTorch 2.13。
- 依赖清单见 `requirements.txt`，安装方式：

```bash
pip install -r requirements.txt
```

- 案例脚本大多依赖“当前工作目录”位于案例所在文件夹（如 `08_CNN`、`09_RNN/案例_生成杰伦歌词`），请在这些文件夹内运行，例如：

```bash
cd 08_CNN
python 图像分类案例.py
```

## 注意事项 / 待改进

- 多个训练脚本未固定随机种子（`torch.manual_seed` 等），同一份代码多次运行结果可能不同。
- `09_RNN` 的歌词案例用到 `jieba` 分词，当前环境可能未安装，运行前先 `pip install jieba`。
- 数据与模型权重已通过 `.gitignore` 排除在版本控制外，本地保留即可。

## 后续学习方向建议

注意力机制与 Transformer → 文本分类 / 机器翻译 / 文本生成 → 迁移学习（fine-tune 预训练模型）→ 把 07-09 的案例整理成统一训练模板（seed / config / train-eval 循环）。