"""GPT 小语言模型（从零实现，不依赖 transformers）。

模块划分：
    config.py     模型 / 训练超参数
    tokenizer.py  字符级分词器
    data.py       语料读取、切分、批采样
    attention.py  自注意力（朴素版 / 在线 softmax 版 / SDPA 版）、KV Cache、GQA
    model.py      完整 GPT-2 架构（多头注意力 + 多层 Transformer + LayerNorm + 位置编码）
    generate.py   采样策略（贪心 / 温度 / Top-k / Top-p）与 KV Cache 增量解码
    trainer.py    预训练 / 微调共用的训练循环
    benchmark.py  注意力性能对比实验
    utils.py      随机种子、设备、日志、绘图、内存统计等工具
"""
