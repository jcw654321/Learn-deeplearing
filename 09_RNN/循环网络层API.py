#本次输入+上次隐藏状态=本次隐藏状态->本次输出
import torch
import torch.nn as nn
#参1:词向量维度，参2:隐藏状态维度，参3:隐藏层层数
rnn = nn.RNN(input_size = 128,hidden_size = 256,num_layers=1)

#参1:每个句子词的个数 参2:句子的数量 参3:词向量维度
x = torch.randn(size = (5,32,128))

#参1:隐藏层层数和num_layers对应 参2:句子数量 参3:隐藏状态维度
h0 = torch.randn(size = (1,32,256))

output,h1 = rnn(x,h0)
print(output.shape,h1.shape)