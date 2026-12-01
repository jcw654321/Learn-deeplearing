from .dm04_decoder_layer import*

class Decoder(nn.Module):
    def __init__(self,layer,N):
        super().__init__()
        self.layers = clones(layer,N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self,x,past_kvs=None):
        """past_kvs: 长度 N 的列表, 第 i 项是第 i 层上一轮的 (k, v); 返回 (输出, 本轮列表)

        past_kvs=None 表示预填充: 逐层算完, 把每层的 (k, v) 收集起来供后续单 token 解码复用。
        """
        presents = []
        for i, layer in enumerate(self.layers):
            x, present = layer(x, None if past_kvs is None else past_kvs[i])
            presents.append(present)
        return self.norm(x), presents
