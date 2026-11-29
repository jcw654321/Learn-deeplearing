from .dm02_decoder_elements import *

class SublayerConnection(nn.Module):
    def __init__(self,d_model,dropout = 0.1):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(p = dropout)
    def forward(self,x,sublayer):
        return x + self.dropout(sublayer(self.norm(x)))
