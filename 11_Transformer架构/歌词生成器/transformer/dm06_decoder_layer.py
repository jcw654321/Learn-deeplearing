from .dm05_encoder import *


class DecoderLayer(nn.Module):
    def __init__(self,d_model,self_attn,src_attn,feed_forward,dropout = 0.1):
        super().__init__()
        self.d_model = d_model
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward

        self.layers = clones(SublayerConnection(d_model,dropout),3)

    def forward(self,x,encoder_output,source_mask,target_mask):
        #掩码多头自注意力机制层
        x = self.layers[0](x,lambda x:self.self_attn(x,x,x,target_mask))
        #多头注意力机制层(编码器->解码器)
        x = self.layers[1](x,lambda x:self.src_attn(x,encoder_output,encoder_output,source_mask))
        #前馈全连接层
        x = self.layers[2](x,self.feed_forward)

        return x



