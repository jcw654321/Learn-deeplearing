import torch
import torch.nn as nn
import matplotlib.pyplot as plt


img = plt.imread("data/1.jpg")
img2 = torch.tensor(img, dtype=torch.float32)  #HWC [1024,1024,3]
img3 = img2.permute(2, 0, 1)  #HWC -> CHW [3,1024,1024]
img4 = img3.unsqueeze(0)  #因为只有一张图片，所以需要增加一个维度 [1,3,1024,1024]
print(img4.shape)
#参1：输入通道数，参2：输出通道数，参3：卷积核大小，参4：填充大小，参5：是否使用偏置
conv = nn.Conv2d(3,4,kernel_size=3,padding=1,bias=False)
img5 = conv(img4)
print(img5.shape) #[1,4,1024,1024]
img6 = img5.squeeze(0).permute(1, 2, 0) #转CHW -> HWC
plt.imshow(img6[:,:,2].detach().numpy())
plt.show()


