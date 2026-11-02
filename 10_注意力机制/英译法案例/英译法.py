import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import time
import random
import matplotlib.pyplot as plt
import re

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SOS_token = 0
EOS_token = 1
MAX_LENGTH = 10
data_path = 'data/eng-fra-v2.txt'


def normalize_string(s):
    s = s.lower().strip()                             # 转小写
    s = re.sub(r"([.!?])", r" \1", s)     # 在句号、问号、感叹号前加空格
    s = re.sub(r"[^a-zA-Z.!?]+", r" ", s) # 只保留字母、句号、问号、感叹号
    return s



def getdata():
   with open(data_path,'r',encoding = 'utf-8') as f:
       lines = f.readlines()
       my_pairs = [[normalize_string(s) for s in line.strip().split('\t')]for line in lines]

       english_word2index = {'SOS':0,'EOS':1}
       french_word2index = {'SOS':0,'EOS':1}
       english_word_n = 2
       french_word_n = 2

       for pair in my_pairs:
           for word in pair[0].split(' '):
               if word not in english_word2index:
                   english_word2index[word] = english_word_n
                   english_word_n += 1

       for pair in my_pairs:
           for word in pair[1].split(' '):
               if word not in french_word2index:
                   french_word2index[word] = french_word_n
                   french_word_n += 1

       english_index2word = {v:k for k,v in english_word2index.items()}
       french_index2word = {v:k for k,v in french_word2index.items()}
   return english_word2index,english_index2word,french_word2index,french_index2word,english_word_n,french_word_n,my_pairs

english_word2index,english_index2word,french_word2index,french_index2word,english_word_n,french_word_n,my_pairs = getdata()



class MyDataset(Dataset):
    def __init__(self,my_pairs):
        self.my_pairs = my_pairs
        self.sample_len = len(my_pairs)

    def __len__(self):
        return self.sample_len

    def __getitem__(self, idx):
        idx = min(max(idx, 0), self.sample_len - 1)
        x = self.encode(self.my_pairs[idx][0], english_word2index)
        y = self.encode(self.my_pairs[idx][1], french_word2index)
        return torch.tensor(x, device=device), torch.tensor(y, device=device)

    def encode(self, sentence, word2index):
        """把句子转成词索引序列，并截断/填充到 MAX_LENGTH，保证注意力维度固定"""
        indexes = [word2index[w] for w in sentence.split(' ') if w in word2index]
        indexes.append(EOS_token)
        if len(indexes) > MAX_LENGTH:
            indexes = indexes[:MAX_LENGTH]
        else:
            indexes += [0] * (MAX_LENGTH - len(indexes))
        return indexes

def get_dataloader(my_pairs,batch_size):
    dataset = MyDataset(my_pairs)
    dataloader = DataLoader(dataset,batch_size=batch_size,shuffle=True)
    return dataloader



class EncoderRNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(EncoderRNN, self).__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(input_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)

    def forward(self, input, hidden):
        output = self.embedding(input)
        output, hidden = self.gru(output, hidden)
        return output, hidden

    def initHidden(self):
        return torch.zeros(1, 1, self.hidden_size, device=device)



class AttnDecoder(nn.Module):
    """带注意力机制的解码器：在生成每个目标词时，自适应地关注输入句子不同位置的编码器输出"""

    def __init__(self, output_size, hidden_size, dropout_P=0.1, max_length=MAX_LENGTH):
        super(AttnDecoder, self).__init__()
        self.output_size = output_size      # 输出词表大小（目标语言/法语的词汇数量）
        self.hidden_size = hidden_size      # 隐藏层维度
        self.dropout_P = dropout_P          # dropout 概率，用于随机失活防止过拟合
        self.max_length = max_length        # 允许生成的最大序列长度（决定注意力权重的维度）

        self.embedding = nn.Embedding(self.output_size, hidden_size )   # 词嵌入层：将目标语词索引映射为维度为 2*hidden 的稠密向量
        self.attn = nn.Linear(hidden_size * 2, max_length)                 # 注意力层：由当前嵌入与隐状态拼接后，计算出对每个输入位置的注意力打分
        self.attn_combine = nn.Linear(hidden_size * 2, hidden_size)        # 注意力合并层：将(词嵌入 + 上下文向量)拼接后压缩回 hidden 维度
        self.dropout = nn.Dropout(dropout_P)                               # dropout 层，训练时对嵌入结果随机置零
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)      # GRU 循环网络层，逐步解码生成隐状态
        self.out = nn.Linear(self.hidden_size, self.output_size)           # 输出层：将 GRU 隐状态映射到目标词表，得到每个词的预测分数

    def forward(self, input, hidden, encoder_outputs):
        # input:(1,1)  hidden:(1,1,hidden)  encoder_outputs:(1,MAX_LENGTH,hidden)
        embedded = self.embedding(input)                    # (1,1,hidden)
        embedded = self.dropout(embedded)
        embedded_ = embedded[:, 0, :]                       # (1,hidden) 去掉序列维
        hidden_ = hidden[0]                                 # (1,hidden) 取顶层隐状态

        # 拼接当前词嵌入与隐状态 -> 注意力打分 -> softmax，得到对每个输入位置的权重
        attn_weights = F.softmax(self.attn(torch.cat((embedded_, hidden_), 1)), dim=1)   # (1,MAX_LENGTH)
        # 用注意力权重对编码器所有位置输出加权求和，得到上下文向量
        attn_applied = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)             # (1,1,hidden)

        output = torch.cat((embedded_, attn_applied[:, 0, :]), 1)    # (1,2*hidden) 融合词嵌入与上下文
        output = self.attn_combine(output).unsqueeze(1)             # (1,1,hidden) 压回 hidden 维并加回序列维
        output, hidden = self.gru(output, hidden)                   # 关键：解包并更新 hidden

        output = self.out(output[:, 0, :])                          # (1,vocab) 映射到目标词表
        return output, hidden, attn_weights


my_lr,epochs,teacher_forcing_ratio,print_interval_num,plot_interval_num = 1e-4,5,0.5,1000,100

def train_iters(x,y,my_encoder_rnn,my_attn_decoder_rnn,myadam_encoder,myadam_decoder,my_crossEntropyLoss):
    encoder_hidden = my_encoder_rnn.initHidden()
    encoder_output, encoder_hidden = my_encoder_rnn(x, encoder_hidden)   # encoder_output:(1,MAX_LENGTH,hidden)

    decoder_hidden = encoder_hidden
    input_y = torch.tensor([[SOS_token]], device=device)

    my_loss = 0.0
    y_len = y.shape[1]
    use_teacher_forcing = True if random.random() < teacher_forcing_ratio else False

    if use_teacher_forcing:
        for i in range(y_len):
            output_y, decoder_hidden, attn_weights = my_attn_decoder_rnn(input_y, decoder_hidden, encoder_output)
            target_y = y[0][i].view(1)
            my_loss += my_crossEntropyLoss(output_y, target_y)
            input_y = y[0][i].view(1, -1)
    else:
        for i in range(y_len):
            output_y, decoder_hidden, attn_weights = my_attn_decoder_rnn(input_y, decoder_hidden, encoder_output)
            target_y = y[0][i].view(1)
            my_loss += my_crossEntropyLoss(output_y, target_y)
            topv, topi = output_y.topk(1)
            if topi.item() == EOS_token:
                break
            else:
                input_y = topi.detach()

    myadam_encoder.zero_grad()
    myadam_decoder.zero_grad()
    my_loss.backward()
    myadam_encoder.step()
    myadam_decoder.step()
    return my_loss.item() / y_len



def train_seq2seq():
    my_dataloder = get_dataloader(my_pairs,1)
    my_encoder_rnn = EncoderRNN(english_word_n,256).to(device)
    my_attn_decoder_rnn = AttnDecoder(french_word_n,256,0.1,10).to(device)

    myadam_encoder = optim.Adam(my_encoder_rnn.parameters(),lr = my_lr)
    myadam_decoder = optim.Adam(my_attn_decoder_rnn.parameters(),lr = my_lr)

    my_crossEtrophy_loss = nn.CrossEntropyLoss()

    plot_loss_list = []

    for epoch_idx in range(1,epochs + 1):
        print_loss_total,plot_loss_total = 0.0,0.0
        start_time = time.time()

        for item,(x,y) in enumerate(my_dataloder):
            my_loss = train_iters(x,y,my_encoder_rnn,my_attn_decoder_rnn,myadam_encoder,myadam_decoder,my_crossEtrophy_loss)
            print_loss_total += my_loss
            plot_loss_total += my_loss
            if (item+1) % print_interval_num == 0:
                print(f"Epoch [{epoch_idx}/{epochs}],Loss: {my_loss:.4f}, Time: {time.time()-start_time:.2f}s")
            if (item+1) % plot_interval_num == 0:
                plot_loss_list.append(plot_loss_total / plot_interval_num)
                plot_loss_total = 0.0

        torch.save(my_encoder_rnn.state_dict(),f'./model/my_encoder_rnn_{epoch_idx}.pth')
        torch.save(my_attn_decoder_rnn.state_dict(),f'./model/my_attn_decoder_rnn_{epoch_idx}.pth')

    plt.figure()
    plt.plot(plot_loss_list)
    plt.show()

    return plot_loss_list







if __name__ == "__main__":
    train_seq2seq()