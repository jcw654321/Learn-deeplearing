from .dm04_decoder_layer import*

class Decoder(nn.Module):
    def __init__(self,layer,N):
        super().__init__()
        self.layers = clones(layer,N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self,x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
