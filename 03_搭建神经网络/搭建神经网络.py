#1.定义一个类，继承nn.module
#2.在_init_方法中，搭建神经网络
#3.在forward()方法中前向传播


import torch
import torch.nn as nn
from torchsummary import summary

class my_model(nn.Module):
#todo:1.在_init_方法中，完成初始化
    def __init__(self):
        super(my_model, self).__init__()
        self.linear1 = nn.Linear(3, 3) #隐藏层1
        self.linear2 = nn.Linear(3, 2) #隐藏层2
        self.out = nn.Linear(2, 2) #输出层
        #对隐藏层进行初始化
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)
        nn.init.xavier_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

#todo:2.完成前向传播
    def forward(self, x):    #实例化时自动执行
        x = torch.sigmoid(self.linear1(x))
        x = torch.relu(self.linear2(x))
        x = torch.softmax(self.out(x), dim=-1)  #dim = -1表示按行计算，一条一条样本处理
        return x  # 返回预测值


def train():
    model = my_model()
    data = torch.randn(size = (5,3))
    print(data)
    output = model(data)
    print(output)

    summary(model,input_size = (5,3))

    print("============查看模型参数============")
    for name, param in model.named_parameters():
        print(f'name:{name}')
        print(f'param:{param}\n')



if __name__ == '__main__':
    train()
