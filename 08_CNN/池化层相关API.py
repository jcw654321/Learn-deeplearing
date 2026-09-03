#作用:降维,且不改变通道数
#方式:取最大值(最大池化),取平均值(平均池化)

import torch
import torch.nn as nn

t1 = torch.tensor([[[1,2,3],[4,5,6],[7,8,9]],
                   [ [10,11,12],[13,14,15],[16,17,18]],
                    [[19,20,21],[22,23,24],[25,26,27]]])
print(t1.shape)

p1 = torch.nn.AvgPool2d(kernel_size=2, stride=1, padding=0)
t2 = p1(t1)
print(t2)

p2 = torch.nn.MaxPool2d(kernel_size=2, stride=1, padding=0)
t3 = p2(t1)
print(t3)

