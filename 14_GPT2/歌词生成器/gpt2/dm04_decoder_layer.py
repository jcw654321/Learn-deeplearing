from .dm03_decoder_sublayer import*


class DecoderLayer(nn.Module):
    def __init__(self,d_model,self_attn,feed_forward,dropout = 0.1):
        super().__init__()
        self.d_model = d_model
        self.self_attn = self_attn
        self.feed_forward = feed_forward

        self.sublayer = clones(SublayerConnection(d_model,dropout),2)

    def forward(self,x,past_kv=None):
        """past_kv: 本层上一轮缓存的 (k, v); 返回 (输出, 本轮缓存的 (k, v))

        预填充(past_kv=None): q_len == k_len, is_causal=True 由 SDPA 内部处理, 不建掩码张量
        增量  (past_kv 存在): q_len == 1, 单个 query 对所有历史 key 天然可见, 不用掩码
                              (若将来一次提交多个 token, 这里要改成带偏移的下三角)
        """
        present = None

        def _self_attn(h):
            nonlocal present
            out, present = self.self_attn(h, h, h, past_kv is None, past_kv)
            return out

        x = self.sublayer[0](x, _self_attn)
        x = self.sublayer[1](x, self.feed_forward)

        return x, present



