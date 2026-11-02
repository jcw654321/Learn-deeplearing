from dm01_input import*
from dm02_encoder_element import*
from dm03_encoder_sublayer import*


class EncoderLayer(nn.Module):
    def __init__(self,d_model,self_attn,feed_forward,dropout = 0.1):
        super().__init__()
        self.d_model = d_model
        self.self_attn = self_attn
        self.feed_forward = feed_forward

        self.sublayer = clones(SublayerConnection(d_model,dropout),2)

    def forward(self,x,mask):
        x = self.sublayer[0](x,lambda x:self.self_attn(x,x,x,mask))
        x = self.sublayer[1](x,lambda x:self.feed_forward(x))

        return x



def test_encoder_layer():
    x = torch.randint(0,100,(2,4)) #Long类型词索引,取值[0,100)
    embed = Embedding(100,512)
    position = PositionalEncoding(0.1,512)
    encoder_layer = EncoderLayer(512,MultiHeadedAttention(512,8),FeedForward(512,2048))
    x = embed(x)
    x = position(x)
    mask = torch.ones(2,4,4) #1=保留,0=屏蔽
    x = encoder_layer(x,mask)
    return x

if __name__ == '__main__':
    x =  test_encoder_layer()
    print(x.shape)
    print(x[:1,:2,:5])
