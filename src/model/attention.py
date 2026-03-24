import torch 
import torch.nn as nn 
import torch.nn.functional as F 
import math 
import copy 

def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)]) 

def scaled_dot_product_attention(query, key, value, mask=None, dropout=None):
    # qry, key, val: (batch_size, h, seq_len, d_k) 
    d_k = query.size(-1) 
    # scores: (batch_size, h, seq_len_q, seq_len_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None: 
        # mask (batch_size, 1, 1, seq_len) or (batch_size, 1, seq_len_q, seq_len_k)
        # use mask on attention but not input 
        scores = scores.masked_fill(mask, -1e9) 

    p_attn = F.softmax(scores, dim=-1) 
    if dropout is not None: 
        p_attn = dropout(p_attn) 
    
    # batch_size, h, ((seq_len_q, seq_len_k), (seq_len_v, d_k)->(seq_len_q, d_k)) vector qry at feature d_k 
    return torch.matmul(p_attn, value), p_attn 


class MultiHeadAttention(nn.Module):
    def __init__(self, h: int, d_model: int, dropout: float=0.1): 
        super().__init__() 
        assert d_model % h == 0 
        self.d_k = d_model // h 
        self.h = h 
        self.linears = clones(nn.Linear(d_model, d_model), 4) # W^Q, W^K, W^V, W^O
        self.attn = None 
        self.dropout = nn.Dropout(p=dropout) 

    def forward(self, query, key, value, mask=None): 
        # qry, key, val: (batch_size, seq_len, d_model) 
        
        if mask is not None: 
            # -> (batch_size, 1, 1, seq_len):padding_mask or (batch_size, 1, seq_len_q, seq_len_k):look_ahead_mask
            mask = mask.unsqueeze(1) 

        batch_size = query.size(0) 
        
        # l(x): (batch_size, seq_len, d_model); view(): (batch_size, seq_len, h, d_k); transpose(): (batch_size, h, seq_len, d_k)
        # qry, key, value seq_len may not eq 
        query, key, value = [
            l(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2) 
            for l, x in zip(self.linears, (query, key, value)) # break at W^O
        ]

        x, self.attn = scaled_dot_product_attention(
            query, key, value, mask, self.dropout
        )
        # batch_size, h, seq_len_q, d_k -> batch_size, seq_len_q, h, d_k
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, -1, self.h * self.d_k) 
        return self.linears[-1](x) 


