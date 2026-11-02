from dm08_output import *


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



def make_model():
    c = copy.deepcopy

    source_embed = Embedding(vocab_size = 1000,d_model = 512)
    source_position = PositionalEncoding(d_model = 512,dropout=0.1)
    self_attn = MultiHeadAttention(embed_dim = 512,head = 8)
    ff = FeedForward(d_model = 512,d_ff = 2048)
    encoder_layer = EncoderLayer(d_model = 512, self_attn = self_attn, feed_forward = ff, dropout = 0.1)
    encoder = Encoder(encoder_layer, 6)

    target_embed = c(source_embed)
    target_position = c(source_position)
    self_attn1 = c(self_attn)
    source_attn1 = c(self_attn)
    ff1 = c(ff)
    decoder_layer = DecoderLayer(d_model = 512, self_attn = self_attn1, src_attn = source_attn1, feed_forward = ff1, dropout = 0.1)
    decoder = Decoder(decoder_layer, 6)

    generator = Generator(d_model = 512, vocab_size = 1000)

    transformer = EncoderDecoder(
        nn.Sequential(source_embed, source_position),
        encoder,
        nn.Sequential(target_embed, target_position),
        decoder,
        generator
    )

    return transformer

def test_transformer():
    transformer = make_model()
    source_x = torch.randint(0, 1000, (10, 32))
    target_y = torch.randint(0, 1000, (10, 32))
    source_mask = torch.ones(10, 32,32)
    target_mask = torch.ones(10, 32,32)
    output = transformer(source_x, target_y, source_mask, target_mask)
    print(output.shape)


if __name__ =="__main__":
    transformer = make_model()
    print(transformer)
    test_transformer()