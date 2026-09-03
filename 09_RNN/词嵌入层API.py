#把词索引（或词）转换成向量

import torch
import torch.nn as nn
import jieba


text = "北京冬奥会已经过半，不少外国运动员在完成自己的比赛后踏上归途"
words = jieba.lcut(text)
print(words)
 
embed = nn.Embedding(len(words),4)

for i,word in enumerate(words):
    word_vector = embed(torch.tensor(i))
    print(i,word,word_vector)
