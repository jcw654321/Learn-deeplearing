#相当于RMSprop + momentum
#Mt = β*Mt-1 + (1-β)*Gt
#St = α*St-1 + (1-α)Gt*Gt
#Mt^ = Mt/(1-β^t)
#St^ = St/(1-α^t)
#W新 = W旧 - 学习率* Mt^/(sqrt(St^)+小常数)



import torch
import torch.optim as optim

w = torch.tensor([1.0], requires_grad=True)
optimizer = optim.Adam([w], lr=0.01, betas=(0.9, 0.9)) #betas(β，α)

for i in range(10):
    criterion = ((w ** 2) / 2.0)
    optimizer.zero_grad()
    criterion.sum().backward()
    optimizer.step()
    print(w)

