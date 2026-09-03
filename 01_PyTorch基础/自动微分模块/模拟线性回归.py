import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset  #构造数据集对象
from torch.utils.data import DataLoader  #数据加载器
from torch import nn  #nn模块中有平方损失函数和假设函数
from torch import optim #optim模块有优化器函数
from sklearn.datasets import make_regression #生成回归数据


plt.rcParams['font.sans-serif'] = ['SimHei'] #正常显示中文
plt.rcParams['axes.unicode_minus'] = False #用来正常显示负数


#numpy对象->张量->数据集对象Dataset->数据加载器DataLoader
def creat_dataset():
    x,y,coef =make_regression(
        n_samples = 100,  #样本数
        n_features = 1,  #特征数
        noise = 10,  #噪声 (噪声越大，样本点越散)
        bias = 15,  #偏置 (偏置越大，样本点越偏向y轴正方向)
        coef = True, #是否显示系数
        random_state = 1 #随机种子
    )
    print(type(x))  #x,y为numpy对象
    x = torch.tensor(x,dtype=torch.float32)
    y = torch.tensor(y,dtype=torch.float32)
    return x,y,coef


def train(x,y,coef):
    dataset = TensorDataset(x,y)
    dataloader = DataLoader(dataset,batch_size=10,shuffle=True)  #分10批，且每轮训练都打乱数据
    model = nn.Linear(1,1) #创建初始回归模型，参1：输入特征维度，参2：输出特征维度
    criterion = nn.MSELoss()  #创建损失函数对象
    optimizer = optim.SGD(model.parameters(),lr=0.01)  #创建优化器对象 参1：模型参数，参2：学习率
    loss_list,total_loss,total_sample = [],0,0,
    for epoch in range(100):
        for x_train,y_train in dataloader:
            y_pred = model(x_train)  #预测值
            loss = criterion(y_pred,y_train.reshape(-1,1))  #自动计算每轮平均损失值
            total_loss += loss.item()  # 累计损失值
            total_sample += 1  # 累计样本数
            optimizer.zero_grad()  # 清空梯度
            loss.backward()  #启动反向传播，计算梯度
            optimizer.step()  #更新参数
        loss_list.append(total_loss / total_sample)  # 累计平均损失值
        print(f"轮数：{epoch+1}，平均损失值{total_loss/total_sample}")  #打印每轮平均损失值       
        total_loss,total_sample = 0,0
    print(f'模型参数  权重{model.weight}，偏置{model.bias}')
    plt.plot(range(len(loss_list)), loss_list, 'b-', label='损失值')
    plt.title('损失值变化曲线')  #标题
    plt.xlabel('轮数')  #X轴标签
    plt.ylabel('损失值')  #Y轴标签
    plt.grid(True)  #显示网格
    plt.show()

    plt.scatter(x, y, label='样本点')  #散点图
    y_pred = model(x).detach()  # 模型直接前向计算，形状 (100,1)
    y_ture = x * coef + 15  # coef 是标量或 (1,) 数组，广播后均为 (100,1)
    plt.plot(x, y_pred, 'r', label='预测值')  #预测值
    plt.plot(x, y_ture, 'g', label='真实值')  #真实值
    plt.legend()
    plt.show()
if __name__ == "__main__":
    x,y,coef = creat_dataset()
    train(x,y,coef)
    print(f"{x},{y},{coef}")