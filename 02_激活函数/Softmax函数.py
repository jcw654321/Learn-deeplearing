#将多分类的结果以概率的形式展出，且概率和为1，最终取概率最大的结果作为分类
import torch

scores = torch.tensor([0.3, 1.0, 0.2, 0.1,0.56,0.21,0.54,0.54])
print(torch.softmax(scores, dim=0))



