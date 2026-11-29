from .dm07_decoder import *


class Generator(nn.Module):
    def __init__(self,d_model,vocab_size):
        super().__init__()
        self.linear = nn.Linear(d_model,vocab_size)

    def forward(self,x):
        return self.linear(x)

