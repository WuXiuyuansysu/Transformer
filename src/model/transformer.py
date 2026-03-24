import torch.nn as nn 
import torch 
import copy 
import torch.nn.functional as F

class Transformer(nn.Module): 
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super().__init__() 
        self.encoder = encoder 
        self.decoder = decoder 
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator 

    def encode(self, src, src_mask): 
        return self.encoder(self.src_embed(src), src_mask) 
    
    def decode(self, memory, src_mask, tgt, tgt_mask): 
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask): 
        memory = self.encode(src, src_mask) 
        return self.decode(memory, src_mask, tgt, tgt_mask)    
    
class Generator(nn.Module): 
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size) 

    def forward(self, x): 
        return F.log_softmax(self.proj(x), dim=-1)
    
def make_model(src_vocab: int, tgt_vocab: int, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1): 
    from .attention import MultiHeadAttention 
    from .components import Embeddings, PositionalEncoding, FeedForward 
    from .encoder import EncoderLayer, EncoderStack 
    from .decoder import DecoderLayer, DecoderStack 

    c = copy.deepcopy 
    attn = MultiHeadAttention(h, d_model) 
    ff = FeedForward(d_model, d_ff, dropout) 
    position = PositionalEncoding(d_model, dropout, max_len=5000) 

    model = Transformer(
        encoder=EncoderStack(EncoderLayer(d_model, c(attn), c(ff), dropout), N), 
        decoder=DecoderStack(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        src_embed=nn.Sequential(Embeddings(src_vocab, d_model), c(position)),
        tgt_embed=nn.Sequential(Embeddings(tgt_vocab, d_model), c(position)),
        generator=Generator(d_model, tgt_vocab) 
    )

    for p in model.parameters():
        if p.dim() > 1: 
            nn.init.xavier_uniform_(p) 
    return model 