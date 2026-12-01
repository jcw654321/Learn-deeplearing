from .dm06_output import *


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=256, head=4, d_ff=None, N=4,
                 max_len=256, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.max_len = max_len

        self.embed = Embedding(vocab_size, d_model)
        self.pos = LearnedPositionalEncoding(dropout, d_model, max_len)
        layer = DecoderLayer(d_model, MultiHeadAttention(d_model, head, dropout),
                             FeedForward(d_model, d_ff, dropout), dropout)
        self.decoder = Decoder(layer, N)
        self.generator = Generator(d_model, vocab_size)

        self.generator.linear.weight = self.embed.embed.weight     # weight tying
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("linears.3.weight") or name.endswith("linear2.weight"):
                nn.init.normal_(p, 0, 0.02 / math.sqrt(2 * N))

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.N = N

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, idx, targets=None, past_len=0, past_key_values=None, use_cache=False):
        """past_len:        已处理的位置数, 增量解码时让可学习位置编码取到正确位置
           past_key_values: Decoder 上一轮返回的每层 (k, v) 列表
           use_cache:       True 时额外返回 presents。默认 False, 保持 `logits, loss = model(...)`
                            在所有训练/评估代码里的解包方式不变。
        """
        B, T = idx.shape
        assert past_len + T <= self.max_len, f"位置 {past_len + T} 超过 max_len={self.max_len}"

        x = self.pos(self.embed(idx), past_len=past_len)
        x, presents = self.decoder(x, past_key_values if use_cache else None)
        logits = self.generator(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        if use_cache:
            return logits, loss, presents
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
