import torch

w = torch.tensor(10,requires_grad=True,dtype=torch.float)
for i in range(100):
    loss = w**2 + 2*w + 1
    loss.sum().backward()   #启动反向传播(只能对标量)，对相关参数求偏导并赋值给grad属性
    print(w)
    w.data = w.data - 0.01*w.grad  #w新 = w旧 - 学习率*梯度
    if w.grad is not None:
        w.grad.data.zero_()  #清空梯度，防止梯度累积
