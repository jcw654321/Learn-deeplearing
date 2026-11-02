#根据提供的人名来判断该用户属于哪个国家


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset,DataLoader
import string
import time
import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

all_letters = string.ascii_letters + " .,;'"  #获取常用字符
n_letters = len(all_letters)

# 读取数据文件（# 读取数据文件（制表符分隔，无表头：第一列人名，第二列国家）
df = pd.read_csv('data/name_classfication.txt', sep='\t', header=None, names=['name', 'country'], encoding='utf-8')

# 提取所有国家名（按文件中出现顺序去重）
categories = df['country'].unique().tolist()
n_categories = len(categories)  # 获取国家类别数


def read_data(filename):
    my_list_x,my_list_y = [],[]
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            if len(line) <= 5:
                continue
            x,y = line.strip().split('\t')
            my_list_x.append(x)  # 增加数据
            my_list_y.append(y)  # 增加标签
    return my_list_x,my_list_y


class NameClassDataset(Dataset):
    def __init__(self,my_list_x,my_list_y):
        self.my_list_x = my_list_x
        self.my_list_y = my_list_y
        self.sample_num = len(my_list_x)

    def __len__(self):
        return self.sample_num

    def __getitem__(self, idx):
        """
        根据指定的索引，获取其对应的样本，并进行one-hot编码和张量转换
        :param idx: 索引
        :return: tensor_x:人名(特征)的one-hot编码 tensor_y:国家(标签)的one-hot编码
        """
        idx = min(max(idx, 0), len(self.my_list_x) - 1)
        x = self.my_list_x[idx]
        y = self.my_list_y[idx]
        tensor_x = torch.zeros(len(x), n_letters)
        for i, char in enumerate(x):
            tensor_x[i, all_letters.find(char)] = 1

        tensor_y = torch.zeros(n_categories)
        tensor_y[categories.index(y)] = 1

        return tensor_x, tensor_y


def get_DataLoader():
    my_list_x,my_list_y = read_data('data/name_classfication.txt')
    dataset = NameClassDataset(my_list_x,my_list_y)
    my_dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    # for i, (x, y) in enumerate(my_dataloader):
    #     print(x, y)
    #     break
    return my_dataloader

class My_RNN(nn.Module):
    def __init__(self,input_size,hidden_size,output_size,n_layers = 1):
        super(My_RNN, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.rnn = nn.RNN(input_size, hidden_size, n_layers)
        self.fc = nn.Linear(hidden_size, output_size)   # 全连接层,处理最后一个时间步的输出

        self.softmax = nn.LogSoftmax(dim=-1) #如果损失函数是NLLLoss，则使用LogSoftmax,若是CrossEntropyLoss，则不用

    def forward(self, input, hidden):
        input = input.unsqueeze(1)  # 增加一个维度,input的形状为[seq_len, batch_size, input_size],但输入的input的形状为[seq_len, input_size]
        output, hidden = self.rnn(input, hidden)
        tmp_output = output[-1]  # 获取最后一个时间步的输出
        output = self.fc(tmp_output)
        output = self.softmax(output)
        return output, hidden

    def init_hidden(self):
        hidden = torch.zeros(self.n_layers, 1, self.hidden_size) #参2: batch_size
        return hidden

class My_LSTM(nn.Module):
    def __init__(self,input_size,hidden_size,output_size,n_layers = 1):
        super(My_LSTM, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.rnn = nn.LSTM(input_size, hidden_size, n_layers)
        self.fc = nn.Linear(hidden_size, output_size)   # 全连接层,处理最后一个时间步的输出

        self.softmax = nn.LogSoftmax(dim=-1) #如果损失函数是NLLLoss，则使用LogSoftmax,若是CrossEntropyLoss，则不用

    def forward(self, input, hidden,c):
        input = input.unsqueeze(1)  # 增加一个维度,input的形状为[seq_len, batch_size, input_size],但输入的input的形状为[seq_len, input_size]
        output, (hidden,cn) = self.rnn(input,( hidden,c))
        tmp_output = output[-1]  # 获取最后一个时间步的输出
        output = self.fc(tmp_output)
        output = self.softmax(output)
        return output, hidden,cn

    def init_hidden(self):
        hidden = torch.zeros(self.n_layers, 1, self.hidden_size) #参2: batch_size
        c = torch.zeros(self.n_layers, 1, self.hidden_size)
        return hidden,c

class My_GRU(nn.Module):
    def __init__(self,input_size,hidden_size,output_size,n_layers = 1):
        super(My_GRU, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.rnn = nn.GRU(input_size, hidden_size, n_layers)
        self.fc = nn.Linear(hidden_size, output_size)   # 全连接层,处理最后一个时间步的输出

        self.softmax = nn.LogSoftmax(dim=-1) #如果损失函数是NLLLoss，则使用LogSoftmax,若是CrossEntropyLoss，则不用

    def forward(self, input, hidden):
        input = input.unsqueeze(1)  # 增加一个维度,input的形状为[seq_len, batch_size, input_size],但输入的input的形状为[seq_len, input_size]
        output, hidden = self.rnn(input, hidden)
        tmp_output = output[-1]  # 获取最后一个时间步的输出
        output = self.fc(tmp_output)
        output = self.softmax(output)
        return output, hidden

    def init_hidden(self):
        hidden = torch.zeros(self.n_layers, 1, self.hidden_size) #参2: batch_size
        return hidden

def train_rnn():
    my_list_x,my_list_y = read_data("data/name_classfication.txt")
    name_class_dataset = NameClassDataset(my_list_x,my_list_y)

    input_size,n_hidden,output_size = n_letters,128,n_categories

    my_rnn = My_RNN(input_size,n_hidden,output_size)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(my_rnn.parameters(), lr=0.001)

    start_time = time.time()
    total_iter_num = 0      #已训练样本数
    total_loss = 0.0        #累计损失和
    total_loss_list = []    #每100个样本统计一次平均损失构成的列表
    total_acc_num = 0       #已训练的样本预测成功总数
    total_acc_list = []     #每100个样本统计一次准确率构成的列表
    epochs = 3

    for epoch in range(epochs):
        print(f"epoch: {epoch+1}/{epochs}")
        train_dataloader = DataLoader(name_class_dataset, batch_size=1, shuffle=True)

        for i,(x,y) in enumerate(train_dataloader):
            output,hidden = my_rnn(x[0],my_rnn.init_hidden())
            loss = criterion(output, torch.argmax(y, dim=1))  # NLLLoss的target需要类别索引,不能传one-hot
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_iter_num += 1
            total_loss += loss.item()
            pred_tag = torch.argmax(output).item()
            total_acc_num += 1 if pred_tag == torch.argmax(y).item() else 0

            if total_iter_num % 100 == 0:
                avg_loss = total_loss / total_iter_num
                total_loss_list.append(avg_loss)
                avg_acc = total_acc_num / total_iter_num
                total_acc_list.append(avg_acc)

            if total_iter_num % 2000 == 0:
                avg_loss = total_loss / total_iter_num
                avg_acc = total_acc_num / total_iter_num
                end_time = time.time()
                print(f"total_iter_num: {total_iter_num}, avg_loss: {avg_loss:.4f}, avg_acc: {avg_acc:.4f}, time: {end_time - start_time}")

        torch.save(my_rnn.state_dict(),f=f"model/rnn_name_classfication_epoch{epoch+1}.pth")

    total_time = time.time() - start_time
    print(f"第{epochs}轮训练结束，总耗时: {total_time}秒")

    return total_loss_list, total_acc_list, total_time

def train_lstm():
    my_list_x,my_list_y = read_data("data/name_classfication.txt")
    name_class_dataset = NameClassDataset(my_list_x,my_list_y)

    input_size,n_hidden,output_size = n_letters,128,n_categories

    my_lstm = My_LSTM(input_size,n_hidden,output_size)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(my_lstm.parameters(), lr=0.001)

    start_time = time.time()
    total_iter_num = 0      #已训练样本数
    total_loss = 0.0        #累计损失和
    total_loss_list = []    #每100个样本统计一次平均损失构成的列表
    total_acc_num = 0       #已训练的样本预测成功总数
    total_acc_list = []     #每100个样本统计一次准确率构成的列表
    epochs = 3

    for epoch in range(epochs):
        print(f"epoch: {epoch+1}/{epochs}")
        train_dataloader = DataLoader(name_class_dataset, batch_size=1, shuffle=True)

        for i,(x,y) in enumerate(train_dataloader):
            hidden,c = my_lstm.init_hidden()
            output,hidden,c = my_lstm(x[0],hidden,c)
            loss = criterion(output, torch.argmax(y, dim=1))  # NLLLoss的target需要类别索引,不能传one-hot
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_iter_num += 1
            total_loss += loss.item()
            pred_tag = torch.argmax(output).item()
            total_acc_num += 1 if pred_tag == torch.argmax(y).item() else 0

            if total_iter_num % 100 == 0:
                avg_loss = total_loss / total_iter_num
                total_loss_list.append(avg_loss)
                avg_acc = total_acc_num / total_iter_num
                total_acc_list.append(avg_acc)

            if total_iter_num % 2000 == 0:
                avg_loss = total_loss / total_iter_num
                avg_acc = total_acc_num / total_iter_num
                end_time = time.time()
                print(f"total_iter_num: {total_iter_num}, avg_loss: {avg_loss:.4f}, avg_acc: {avg_acc:.4f}, time: {end_time - start_time}")

        torch.save(my_lstm.state_dict(),f=f"model/lstm_name_classfication_epoch{epoch+1}.pth")

    total_time = time.time() - start_time
    print(f"第{epochs}轮训练结束，总耗时: {total_time}秒")

    return total_loss_list, total_acc_list, total_time

def train_gru():
    my_list_x,my_list_y = read_data("data/name_classfication.txt")
    name_class_dataset = NameClassDataset(my_list_x,my_list_y)

    input_size,n_hidden,output_size = n_letters,128,n_categories

    my_gru = My_GRU(input_size,n_hidden,output_size)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(my_gru.parameters(), lr=0.001)

    start_time = time.time()
    total_iter_num = 0      #已训练样本数
    total_loss = 0.0        #累计损失和
    total_loss_list = []    #每100个样本统计一次平均损失构成的列表
    total_acc_num = 0       #已训练的样本预测成功总数
    total_acc_list = []     #每100个样本统计一次准确率构成的列表
    epochs = 3

    for epoch in range(epochs):
        print(f"epoch: {epoch+1}/{epochs}")
        train_dataloader = DataLoader(name_class_dataset, batch_size=1, shuffle=True)

        for i,(x,y) in enumerate(train_dataloader):
            output,hidden = my_gru(x[0],my_gru.init_hidden())
            loss = criterion(output, torch.argmax(y, dim=1))  # NLLLoss的target需要类别索引,不能传one-hot
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_iter_num += 1
            total_loss += loss.item()
            pred_tag = torch.argmax(output).item()
            total_acc_num += 1 if pred_tag == torch.argmax(y).item() else 0

            if total_iter_num % 100 == 0:
                avg_loss = total_loss / total_iter_num
                total_loss_list.append(avg_loss)
                avg_acc = total_acc_num / total_iter_num
                total_acc_list.append(avg_acc)

            if total_iter_num % 2000 == 0:
                avg_loss = total_loss / total_iter_num
                avg_acc = total_acc_num / total_iter_num
                end_time = time.time()
                print(f"total_iter_num: {total_iter_num}, avg_loss: {avg_loss:.4f}, avg_acc: {avg_acc:.4f}, time: {end_time - start_time}")

        torch.save(my_gru.state_dict(),f=f"model/gru_name_classfication_epoch{epoch+1}.pth")

    total_time = time.time() - start_time
    print(f"第{epochs}轮训练结束，总耗时: {total_time}秒")

    return total_loss_list, total_acc_list, total_time

#可视化对比
def dm_draw_loss_acc():
    total_loss_list_rnn, total_acc_list_rnn, total_time_rnn = train_rnn()
    total_loss_list_lstm, total_acc_list_lstm, total_time_lstm = train_lstm()
    total_loss_list_gru, total_acc_list_gru, total_time_gru = train_gru()

    plt.figure(figsize=(10,5))
    plt.plot(total_loss_list_rnn, label='RNN', color='r')
    plt.plot(total_loss_list_lstm, label='LSTM', color='g')
    plt.plot(total_loss_list_gru, label='GRU', color='b')
    plt.title("损失值变化曲线")
    plt.xlabel("训练步数(每100步)")
    plt.ylabel("损失值")
    plt.grid(True, linestyle='--', linewidth=0.7)
    plt.legend(loc = 'upper right')
    plt.savefig("./模型对比可视化/损失值变化曲线.png")
    plt.show()

    plt.figure(figsize=(10,5))
    plt.plot(total_acc_list_rnn, label='RNN', color='r')
    plt.plot(total_acc_list_lstm, label='LSTM', color='g')
    plt.plot(total_acc_list_gru, label='GRU', color='b')
    plt.title("准确率变化曲线")
    plt.xlabel("训练步数(每100步)")
    plt.ylabel("准确率")
    plt.grid(True, linestyle='--', linewidth=0.7)
    plt.legend(loc = 'upper right')
    plt.savefig("./模型对比可视化/准确率变化曲线.png")
    plt.show()

    plt.figure(figsize=(10,5))
    x_data = ["RNN", "LSTM", "GRU"]
    y_data = [total_time_rnn, total_time_lstm, total_time_gru]
    plt.bar(x_data, y_data, color=['r', 'g', 'b'])
    plt.title("模型训练时间")
    plt.xlabel("模型")
    plt.ylabel("训练时间")
    plt.grid(True, linestyle='--', linewidth=0.7)
    plt.savefig("./模型对比可视化/模型训练时间.png")
    plt.show()

def lineTotensor(line):
    tensor_x = torch.zeros(len(line),n_letters)
    for i,letter in enumerate(line):
        letter_index = all_letters.find(letter)
        tensor_x[i][letter_index] = 1
    return tensor_x

def predict_rnn(x):
    n_hidden = 128
    x_tensor = lineTotensor(x)
    my_rnn = My_RNN(n_letters,n_hidden,n_categories)
    my_rnn.load_state_dict(torch.load("./model/rnn_name_classfication_epoch3.pth"))
    with torch.no_grad():
        output,hidden = my_rnn(x_tensor,my_rnn.init_hidden())
        topv,topi = output.topk(3,1,True)
        print(f'rnn待预测文本:{x}')
        for i in range(3):
            value = topv[0][i].item()
            category_idx = topi[0][i].item()
            category = categories[category_idx]
            print(f'rnn预测结果: {category}({value:.2f})')

def predict_lstm(x):
    n_hidden = 128
    x_tensor = lineTotensor(x)
    my_lstm = My_LSTM(n_letters,n_hidden,n_categories)
    my_lstm.load_state_dict(torch.load("./model/lstm_name_classfication_epoch3.pth"))
    with torch.no_grad():
        output,hidden = my_lstm(x_tensor,my_lstm.init_hidden())
        topv,topi = output.topk(3,1,True)
        print(f'lstm待预测文本:{x}')
        for i in range(3):
            value = topv[0][i].item()
            category_idx = topi[0][i].item()
            category = categories[category_idx]
            print(f'lstm预测结果: {category}({value:.2f})')

def predict_gru(x):
    n_hidden = 128
    x_tensor = lineTotensor(x)
    my_gru = My_GRU(n_letters,n_hidden,n_categories)
    my_gru.load_state_dict(torch.load("./model/gru_name_classfication_epoch3.pth"))
    with torch.no_grad():
        output,hidden = my_gru(x_tensor,my_gru.init_hidden())
        topv,topi = output.topk(3,1,True)
        print(f'gru待预测文本:{x}')
        for i in range(3):
            value = topv[0][i].item()
            category_idx = topi[0][i].item()
            category = categories[category_idx]
            print(f'gru预测结果: {category}({value:.2f})')

if __name__ == '__main__':
    my_list_x,my_list_y = read_data('data/name_classfication.txt')
    print(len(my_list_x), len(my_list_y))
    get_DataLoader()
    dm_draw_loss_acc()
    predict_rnn("mike")