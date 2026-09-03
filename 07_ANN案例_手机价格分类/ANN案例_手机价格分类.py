#根据手机的20个特征，确认其属于哪个价格区间
#可优化地方
#增加轮数
#增加神经网络深度
#减小初始学习率
#增加批量大小

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time


def creat_dataset():
    data = pd.read_csv("data/手机价格预测.csv")
    x,y = data.iloc[:,:-1],data.iloc[:,-1]
    x = x.astype(np.float32)
    transfer = StandardScaler()   #标准化(归一化)处理
    #数据集划分   参1：特征集   参2：标签集   参3：测试集比例   参4：随机种子   参5：分层抽样(参考标签集进行抽取)
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=3,stratify=y)
    x_train = transfer.fit_transform(x_train)   #训练集标准化
    x_test = transfer.transform(x_test)   #测试集标准化
    y_train = y_train.astype(np.int64)   #标签集转换为int64
    y_test = y_test.astype(np.int64)   #标签集转换为int64
    train_dataset = TensorDataset(torch.tensor(x_train),torch.tensor(y_train.values))   #创建训练数据集
    test_dataset =  TensorDataset(torch.tensor(x_test),torch.tensor(y_test.values))   #创建测试数据集
    return train_dataset,test_dataset,x_train.shape[1],len(np.unique(y_train))


class PhonePrice(nn.Module):
    def __init__(self,inout_dim,output_dim):
        super(PhonePrice,self).__init__()
        self.linear1 = nn.Linear(inout_dim,128)
        self.linear2 = nn.Linear(128,256)
        self.output = nn.Linear(256,output_dim)
    def forward(self,x):
        x = torch.relu(self.linear1(x))
        x = torch.relu(self.linear2(x))
        x = self.output(x)  #因为后面要用多分类交叉熵损失函数，所以这里不用加softmax
        return x


def train(train_dataset,input_dim,output_dim):
    train_loader = DataLoader(train_dataset,batch_size=16,shuffle=True)
    model = PhonePrice(input_dim,output_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),lr=0.01,betas=(0.9,0.999))
    for epoch in range(50):
        total_loss,batch_num = 0.0,0
        start = time.time()
        for x,y in train_loader:
            model.train()  #训练模式
            optimizer.zero_grad()
            y_pred = model(x)
            loss = criterion(y_pred,y)
            loss.sum().backward()
            optimizer.step()
            total_loss += loss.item()
            batch_num += 1
        print(f"epoch:{epoch+1},loss:{total_loss/batch_num:.4f},time:{time.time()-start:.2f}")
        torch.save(model.state_dict(),f="model/phone_price.pth")  #保存模型参数


def evaluate(test_dataset,input_dim,output_dim):
    test_loader = DataLoader(test_dataset,batch_size=16,shuffle=False)
    model = PhonePrice(input_dim,output_dim)
    model.load_state_dict(torch.load("model/phone_price.pth"))
    correct = 0
    for x,y in test_loader:
        model.eval()
        y_pred = model(x)
        y_pred = torch.argmax(y_pred,dim=1)  #由于模型没有用softmax，所以这里用argmax取最大值的索引作为预测结果
        correct += (y_pred == y).sum().item()
    print(f"accuracy:{correct/len(test_dataset):.4f}")


if __name__ == "__main__":
    train_dataset, test_dataset,inout_dim,output_dim = creat_dataset()
    train(train_dataset,inout_dim,output_dim)
    evaluate(test_dataset,inout_dim,output_dim)