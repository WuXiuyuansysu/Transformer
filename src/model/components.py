import torch 
import torch.nn as nn 
import math 

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, droupout: float, max_len: int=5000):
        super(PositionalEncoding, self).__init__() 
        self.dropout = nn.Dropout(p=droupout) 
        # for each token give pos_dim = token_fea_dim 
        pe = torch.zeros(max_len, d_model) 
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) 
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-(math.log(10000.0) / d_model))
        )   
        pe[:, 0::2] = torch.sin(position * div_term) 
        pe[:, 1::2] = torch.cos(position * div_term) 
        pe = pe.unsqueeze(0) 
        self.register_buffer('pe', pe) 
    
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        x = x + self.pe[:, :x.size(1)] 
        return self.dropout(x) 
    
class Embeddings(nn.Module): 
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__() 
        self.d_model = d_model 
        self.lut = nn.Embedding(vocab_size, d_model) 

    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        return self.lut(x) * math.sqrt(self.d_model) 
    
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__() 
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model) 

    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        x = self.dropout(torch.relu(self.linear_1(x))) 
        return self.linear_2(x)
    
class LayerNormalization(nn.Module): 
    def __init__(self, features: int, eps: float = 1e-6): 
        super().__init__() 
        self.norm = nn.LayerNorm(features, eps=eps) 

    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        return self.norm(x) 
    
class SublayerConnection(nn.Module):
    def __init__(self, size: int, dropout: float): 
        super().__init__() 
        self.norm = LayerNormalization(size) 
        self.dropout = nn.Dropout(dropout) 
        self.size = size 

    def forward(self, x: torch.Tensor, sublayer: nn.Module) -> torch.Tensor: 
        return x + self.dropout(sublayer(self.norm(x)))