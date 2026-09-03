#共5万张训练集，1万张测试集，10个类别各6000张, 图像大小为32x32x3

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
from torchsummary import summary

BATCH_SIZE = 10

def creat_dataset():
    #参1：数据集保存路径，参2：是否为训练集，参3：数据预处理，参4：是否下载数据集（不用下）
    train_dataset = CIFAR10(root='./data', train=True, transform=ToTensor(), download=True)
    test_dataset = CIFAR10(root='./data', train=False, transform=ToTensor(), download=True)
    return train_dataset, test_dataset

class ImageModel(nn.Module):
    def __init__(self):
        super(ImageModel, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3, padding=0)
        # 卷积后特征图大小为30x30x6
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        # 池化后特征图大小为15x15x6
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=3, padding=0)
        # 卷积后特征图大小为13x13x16
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        # 池化后特征图大小为6x6x16
        # 由于全连接层只能处理二维数据，因此需要将特征图展平，展平后的特征图大小为6*6*16 = 576
        self.fc1 = nn.Linear(in_features=6*6*16, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=80)
        self.output = nn.Linear(in_features=80, out_features=10)

    def forward(self, x):
        # 卷积 -> 激活 -> 池化
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        # 展平
        x = x.view(-1, 6*6*16)  #-1表示自动计算
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.output(x)  # 输出层不加激活函数，后续用CrossEntropyLoss()
        return x

def train(train_dataset):
    dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    model = ImageModel()
    summary(model, (3, 32, 32), batch_size=BATCH_SIZE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999))
    for epoch in range(10):
        total_loss, total_samples, total_correct, start = 0, 0, 0, time.time()
        for x,y in dataloader:
            optimizer.zero_grad()
            y_pred = model(x)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
            total_samples += len(x)
            total_correct += (y_pred.argmax(dim=-1) == y).sum().item()
        print(f'Epoch [{epoch+1}/10], Loss: {total_loss/total_samples:.4f}, Accuracy: {total_correct/total_samples:.4f}, Time: {time.time()-start:.2f}s ')
    torch.save(model.state_dict(), 'model/image_model.pth')

def evaluate(test_dataset):
    dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    model = ImageModel()
    model.load_state_dict(torch.load('model/image_model.pth'))
    model.eval()
    total_loss, total_samples, total_correct = 0, 0, 0
    with torch.no_grad():
        for x,y in dataloader:
            y_pred = model(x)
            y_pred = y_pred.argmax(dim=-1)
            total_samples += len(y)
            total_correct += (y_pred == y).sum().item()
    print(f'Test Accuracy: {total_correct/total_samples:.4f}')



if  __name__ == "__main__":
    train_data,test_data = creat_dataset()
    #train(train_data)
    evaluate(test_data)