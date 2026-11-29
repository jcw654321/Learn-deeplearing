from .dm03_decoder_sublayer import*


class DecoderLayer(nn.Module):
    def __init__(self,d_model,self_attn,feed_forward,dropout = 0.1):
        super().__init__()
        self.d_model = d_model
        self.self_attn = self_attn
        self.feed_forward = feed_forward

        self.sublayer = clones(SublayerConnection(d_model,dropout),2)

    def forward(self,x,):
        mask = causal_mask(x.size(1),x.size(1),x.device)
        x = self.sublayer[0](x,lambda x:self.self_attn(x,x,x,mask))
        x = self.sublayer[1](x,lambda x:self.feed_forward(x))

        return x



