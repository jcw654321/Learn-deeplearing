import torch
import jieba
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import time


# 构建词表
def build_vocab():
    unique_words,all_words = [],[]
    #获取所有不重复的词
    for line in open("./data/jaychou_lyrics.txt",encoding="utf-8"):
        words = jieba.lcut(line)
        all_words.append(words)
        for word in words:
            if word not in unique_words:
                unique_words.append(word)
    word_count = len(unique_words)
    #构建词到索引的映射
    word_to_idx = {word:idx for idx,word in enumerate(unique_words)}
    #将所有行歌词中的词转换为索引
    corpus_idx = []  # 每个句子中各词索引
    for words in all_words:
        tmp = []
        for word in words:
            tmp.append(word_to_idx[word])
        tmp.append(word_to_idx[" "])  # 添加句子结束标志
        corpus_idx.extend(tmp)
    return unique_words, word_to_idx, word_count, corpus_idx

class LyricsDataset(torch.utils.data.Dataset):
    def __init__(self, corpus_idx, num_chars):
        self.corpus_idx = corpus_idx
        self.num_chars = num_chars   # 训练时每个句子中词的个数
        self.word_count = len(self.corpus_idx)
        self.number = self.word_count//self.num_chars

    def __len__(self):
        return self.number

    def __getitem__(self, idx):
        start = min(max(idx,0), self.word_count-self.num_chars-1)
        end = start + self.num_chars
        x = self.corpus_idx[start:end]
        y = self.corpus_idx[start+1:end+1]
        return torch.tensor(x), torch.tensor(y)


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, unique_words_count):
        super(RNN, self).__init__()
        #初始化词嵌入层
        self.ebd = nn.Embedding(unique_words_count, input_size)
        self.hidden_size = hidden_size
        #循环网络层
        self.rnn = nn.RNN(input_size, hidden_size)
        #全连接层
        self.fc = nn.Linear(hidden_size, unique_words_count)

    def forward(self, input, hidden):
        # input: 批量的词索引序列, 形状 (batch_size, 句子长度), 如 (2, 5)
        # hidden: 上一时刻的隐藏状态, 形状 (网络层数, batch_size, hidden_size)

        # 词嵌入层: 将每个词的索引映射为稠密向量
        # 输入 (batch_size, 句子长度) → 输出 (batch_size, 句子长度, input_size)
        input = self.ebd(input)

        # transpose(0, 1): 交换前两维, 将 (batch, seq_len, input_size) 转为 (seq_len, batch, input_size)
        # 因为 nn.RNN 默认 batch_first=False, 要求第一维是序列长度
        # output: 每个时间步的输出, 形状 (seq_len, batch, hidden_size) seq_len为句子数量
        # hidden: 最后一个时间步的隐藏状态, 形状 (1, batch, hidden_size)
        output, hidden = self.rnn(input.transpose(0, 1), hidden)

        # 先转回 (batch, seq_len, hidden) 再展平, 行序与 y.reshape(-1) 对齐(batch优先)
        # 否则行序是时间优先, 与标签错位, 大部分样本会配到错误的"下一词"
        output = output.transpose(0, 1).reshape(-1, output.shape[-1])
        output = self.fc(output)
        # 返回: 所有位置的预测得分(用于交叉熵损失) + 更新后的隐藏状态(用于生成下一个词)
        return output, hidden

    #隐藏层初始化[网络层数,batch,隐藏层维度]
    def init_hidden(self, batch_size):
        # 前导1表示网络层数(num_layers=1), RNN要求隐藏状态必须是三维
        return torch.zeros(1, batch_size, self.hidden_size)



def train():
    # 数据准备: 构建词表 → 切分样本(每条32个连续词) → 分批打乱
    unique_words, word_to_idx, word_count, corpus_idx = build_vocab()
    dataset = LyricsDataset(corpus_idx, 32)
    dataloader = DataLoader(dataset, batch_size=5, shuffle=True)
    # 模型: 嵌入/RNN输入维度128, 隐藏层256, 输出为词表大小
    model = RNN(input_size=128, hidden_size=256, unique_words_count=word_count)
    criterion = nn.CrossEntropyLoss()   # 多分类损失, 预测每个位置的下一个词
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    # 训练 10 轮
    for epoch in range(20):
        start, iter_num, loss_total = time.time(), 0, 0.0  # 记录本轮耗时/批数/累计损失
        for x, y in dataloader:          # x: 当前词序列, y: 错位一位的"下一词"序列
            optimizer.zero_grad()        # 清空上一步梯度
            hidden = model.init_hidden(x.shape[0])  # 每批样本独立初始化隐藏状态
            output, hidden = model(x, hidden)       # 前向传播
            loss = criterion(output, y.reshape(-1)) # 标签展平为1维后与输出对齐计算损失
            loss.backward()              # 反向传播求梯度
            optimizer.step()             # 更新参数
            loss_total += loss.item()    # 累计损失
            iter_num += 1
        print(f"Epoch {epoch+1}, Loss: {loss_total/iter_num}, Time: {time.time()-start}")
    torch.save(model.state_dict(), "./model/rnn_model.pth")  # 保存训练好的模型参数

def evaluate(start_word,sentence_length):
    unique_words,word_to_idx,unique_word_count,corpus_idx = build_vocab()
    model = RNN(128,256,unique_word_count)
    model.load_state_dict(torch.load('./model/rnn_model.pth'))
    hidden = model.init_hidden(1)
    word_idx = word_to_idx[start_word]
    generate_sentence = [word_idx]
    for i in range(sentence_length):
        output,hidden = model(torch.tensor([[word_idx]]),hidden)
        word_idx = torch.argmax(output).item()
        generate_sentence.append(word_idx)
    for word_idx in generate_sentence:
        print(unique_words[word_idx], end=" ")




if __name__ == "__main__":
    unique_words, word_to_idx, word_count, corpus_idx = build_vocab()
    dataset = LyricsDataset(corpus_idx,5)
    train()
    evaluate("西元前",50)