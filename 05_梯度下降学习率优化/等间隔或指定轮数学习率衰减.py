#等间隔学习率衰减 优点:直观，易于调试      缺点:学习率变化较大，可能错过最优解
#适用场景:大型数据集，较为简单任务
#
#指定间隔学习率衰减 优点:易于调试，稳定训练结果      缺点:某些情况可能衰减过快，导致优化提前停止
#适用场景:对训练平稳性要求较高任务

import torch
from torch import optim
import matplotlib.pyplot as plt


lr,epochs,iteration = 0.1,150,10

y_true = torch.tensor([0],dtype=torch.float32)
x = torch.tensor([1.0],dtype=torch.float32)
w = torch.tensor([1.0],requires_grad=True,dtype=torch.float32)

optimizer = optim.SGD([w], lr=lr,momentum=0.9)
#创建学习率衰减对象  参1：优化器对象  参2：间隔轮数  参3：衰减系数
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
#指定间隔 scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50,100], gamma=0.5)
#在milestones中指定的轮数进行学习率衰减

epoch_list,lr_list = [],[]
for epoch in range(epochs):
    epoch_list.append(epoch)
    lr_list.append(scheduler.get_last_lr())
    for batch in range(iteration):
        optimizer.zero_grad()
        loss = (w*x - y_true).pow(2).sum()
        loss.backward()
        optimizer.step()
    scheduler.step()

plt.plot(epoch_list,lr_list)
plt.xlabel('Epoch')
plt.ylabel('Learning Rate')
plt.show()
