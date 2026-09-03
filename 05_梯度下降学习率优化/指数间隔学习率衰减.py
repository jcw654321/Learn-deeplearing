#lr = lr*(gamma)**epoch
#指数间隔学习率衰减 优点:平滑，收敛稳定性较强     缺点:需要较多超参数调优
#适用场景:高精度训练，避免过快收敛
import torch
from torch import optim
import matplotlib.pyplot as plt


lr,epochs,iteration = 0.1,150,10

y_true = torch.tensor([0],dtype=torch.float32)
x = torch.tensor([1.0],dtype=torch.float32)
w = torch.tensor([1.0],requires_grad=True,dtype=torch.float32)

optimizer = optim.SGD([w], lr=lr,momentum=0.9)

scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)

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
