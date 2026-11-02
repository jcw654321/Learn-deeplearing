import torch
import torch.nn as nn
import torch.nn.functional   as F


class my_atten(nn.Module):
    def __init__(self,q_size,k_size,v_size1,v_size2,output_size):
        super().__init__()
        self.q_size = q_size
        self.k_size = k_size
        self.v_size1 = v_size1
        self.v_size2 = v_size2
        self.output_size = output_size

        self.atten = nn.Linear(self.q_size + self.k_size,self.v_size1)
        self.atten_combine = nn.Linear(self.q_size + self.v_size2,self.output_size)

    def forward(self,q,k,v):
        qk_cat = torch.cat((q[0],k[0]),dim = -1)
        print(f"qk_cat形状{qk_cat.shape}")

        atten_scores = self.atten(qk_cat)
        print(f"atten_scores形状{atten_scores.shape}")

        atten_weights = F.softmax(atten_scores,dim = -1)
        print(f"atten_weights形状{atten_weights.shape}")

        atten_weights_expanded = atten_weights.unsqueeze(0)
        atten_applied = torch.bmm(atten_weights_expanded,v)
        print(f"atten_applied形状{atten_applied.shape}")

        output_cat = torch.cat((q,atten_applied),dim = -1)
        print(f"output_cat形状{output_cat.shape}")

        output = self.atten_combine(output_cat)
        print(f"output形状{output.shape}")
        return output,atten_weights


if __name__ == "__main__":
    q_size,k_size,v_size1,v_size2,output_size = 32,32,32,64,32
    q = torch.randn(1,1,q_size)
    k = torch.randn(1,1,k_size)
    v = torch.randn(1,v_size1,v_size2)

    my_atten = my_atten(q_size,k_size,v_size1,v_size2,output_size)
    output,atten_weights = my_atten(q,k,v)
