from dm06_decoder_layer import *


class Decoder(nn.Module):
    def __init__(self,layer,N):
        super().__init__()
        self.layers = clones(layer,N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self,x,encoder_output,source_mask,target_mask):
        for layer in self.layers:
            x = layer(x,encoder_output,source_mask,target_mask)
        return self.norm(x)


def test_Decoder():
    x = torch.randint(0, 100, (2, 4))  # Long类型词索引,取值[0,100)
    y = torch.randint(0, 100, (2, 4))

    embed = Embedding(100, 512)
    position = PositionalEncoding(0.1, 512)
    encoder_layer = EncoderLayer(512, MultiHeadedAttention(512, 8), FeedForward(512, 2048))
    encoder = Encoder(encoder_layer, 6)
    decoder_layer = DecoderLayer(512, MultiHeadedAttention(512, 8), MultiHeadedAttention(512, 8), FeedForward(512, 2048))
    decoder = Decoder(decoder_layer, 6)

    x = embed(x)
    x = position(x)
    y = embed(y)
    y = position(y)

    source_mask = torch.ones(2, 4, 4)  # 1=保留,0=屏蔽
    target_mask = torch.ones(2, 4, 4)  # 1=保留,0=屏蔽

    encoder_output = encoder(x, source_mask)
    decoder_output = decoder(y, encoder_output, source_mask, target_mask)

    return decoder_output

if __name__ == "__main__":
    x = test_Decoder()
    print(x.shape)