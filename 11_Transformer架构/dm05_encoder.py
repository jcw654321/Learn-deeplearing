from dm04_encoder_layer import  *


class Encoder(nn.Module):
    def __init__(self,layer,N):
        super().__init__()
        self.layers = clones(layer,N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self,x,mask):
        for layer in self.layers:
            x = layer(x,mask)
        return self.norm(x)


def test_encoder():
    x = torch.randint(0, 100, (2, 4))  # Long类型词索引,取值[0,100)
    embed = Embedding(100, 512)
    position = PositionalEncoding(0.1, 512)
    encoder_layer = EncoderLayer(512, MultiHeadedAttention(512, 8), FeedForward(512, 2048))
    encoder = Encoder(encoder_layer, 6)
    x = embed(x)
    x = position(x)
    mask = torch.ones(2, 4, 4)  # 1=保留,0=屏蔽
    x = encoder(x, mask)
    return x

if __name__ == "__main__":
    x = test_encoder()
    print(x.shape)
    print(x[:1,:2,:5])
