#y = max(0,x)  计算量较小，训练成本低 收敛速度快
#主要用于隐藏层，且适用于深层网络   导数范围0或1
#LeakyRelu y = max(0.01x,x)   PRelu = max(ax,x)
import torch
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


fig,axes = plt.subplots(1,2)

x = torch.linspace(-20,20,1000,requires_grad=True)
y = torch.relu(x)
axes[0].plot(x.detach(), y.detach())  # 绘图用 detach() 断开梯度，否则 numpy() 报错
axes[0].set_title('Relu函数')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')

y.sum().backward()  # 对 sum 求导，每个 x_i 的梯度恰好是 sigmoid'(x_i)

axes[1].plot(x.detach(), x.grad)  # x.grad 本身不要求梯度，无需再 detach
axes[1].set_title('Relu导函数')
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')
plt.show()