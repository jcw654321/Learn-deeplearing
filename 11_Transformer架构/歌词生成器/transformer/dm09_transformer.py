from .dm08_output import *


class EncoderDecoder(nn.Module):
    def __init__(self,source_embed,encoder,target_embed,decoder,generator):
        super().__init__()
        self.source_embed = source_embed
        self.encoder = encoder
        self.target_embed = target_embed
        self.decoder = decoder
        self.generator = generator

    def encode(self, source_x, source_mask):
        embed_x = self.source_embed(source_x)
        return self.encoder(embed_x, source_mask)

    def decode(self, target_y, encoder_output, source_mask, target_mask):
        embed_y = self.target_embed(target_y)
        return self.decoder(embed_y, encoder_output, source_mask, target_mask)

    def forward(self,source_x,target_y,source_mask,target_mask):
        encoder_output = self.encode(source_x,source_mask)
        decoder_output = self.decode(target_y,encoder_output,source_mask,target_mask)
        output = self.generator(decoder_output)

        return output




def make_model(vocab_size, N=2, d_model=256, head=4, d_ff=1024, dropout=0.1, max_len=512):
    """vocab_size 必须等于实际词表大小；max_len 决定可支持的最长序列（位置编码表长度）"""
    c = copy.deepcopy

    source_embed = nn.Sequential(Embedding(vocab_size, d_model),
                                 PositionalEncoding(dropout, d_model, max_len))
    target_embed = c(source_embed)

    encoder_layer = EncoderLayer(d_model, MultiHeadAttention(d_model, head),
                                 FeedForward(d_model, d_ff), dropout)
    encoder = Encoder(encoder_layer, N)

    # 每个注意力/前馈模块都必须 deepcopy，否则所有层共享同一份参数
    decoder_layer = DecoderLayer(d_model, c(MultiHeadAttention(d_model, head)),
                                 c(MultiHeadAttention(d_model, head)),
                                 FeedForward(d_model, d_ff), dropout)
    decoder = Decoder(decoder_layer, N)

    generator = Generator(d_model, vocab_size)
    return EncoderDecoder(source_embed, encoder, target_embed, decoder, generator)


def test_transformer():
    transformer = make_model(vocab_size=100, N=2, d_model=256, head=4, d_ff=1024, max_len=512)
    x = torch.randint(0, 100, (10, 32))
    mask = torch.tril(torch.ones(32, 32)).unsqueeze(0)   # 因果掩码 (1, 32, 32)
    output = transformer(x, x, mask, mask)
    print(output.shape)   # torch.Size([10, 32, 100])


if __name__ == "__main__":
    test_transformer()