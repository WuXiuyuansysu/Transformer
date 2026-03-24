import torch 
from torch.utils.data import Dataset 
from torch.nn.utils.rnn import pad_sequence
from typing import Dict, Tuple 
import os 
from .tokenizer import load_vocab, sent2ids
from .config import *  
from .utils import subsequence_mask

class MTDataset(Dataset):
    def __init__(self, src_path: str, src_lang: str, tgt_path: str, tgt_lang: str):
        super().__init__() 
        print(f"Loading source sentences from: {src_path}")
        with open(src_path, 'r', encoding='utf-8') as f: 
            self.src_sents = [l.strip() for l in f] 
        print(f"Loading target sentences from: {tgt_path}") 
        with open(tgt_path, 'r', encoding='utf-8') as f:
            self.tgt_sents = [l.strip() for l in f] 
        if len(self.src_sents) != len(self.tgt_sents):
            raise ValueError("Len Not Eq") 
        self.src_lang = src_lang 
        self.tgt_lang = tgt_lang 
        print("Loading vocab")
        self.src_w2i, _ = load_vocab(src_lang) 
        self.tgt_w2i, _ = load_vocab(tgt_lang) 

    def __len__(self) -> int: 
        return len(self.src_sents) 
    
    def __getitem__(self, index: int) -> Tuple[list[int], list[int]]:
        src_sent = self.src_sents[index] 
        tgt_sent = self.tgt_sents[index] 
        src_ids = sent2ids(src_sent, self.src_w2i, self.src_lang) 
        tgt_ids = sent2ids(tgt_sent, self.tgt_w2i, self.tgt_lang) 

        return src_ids, tgt_ids 
    
def collate_fn(batch: list[Tuple[list[int], list[int]]], pad_id: int = PAD_ID) -> Dict[str, torch.Tensor]: 
    src_ids_list = [torch.tensor(item[0], dtype=torch.long) for item in batch]
    tgt_ids_list = [torch.tensor(item[1], dtype=torch.long) for item in batch] 
    
    src_padded = pad_sequence(src_ids_list, batch_first=True, padding_value=pad_id)
    tgt_padded = pad_sequence(tgt_ids_list, batch_first=True, padding_value=pad_id) 
    
    src_mask = (src_padded == pad_id).unsqueeze(1).type(torch.bool) # batch_size, 1, seq_len
    tgt_mask_pad = (tgt_padded == pad_id).unsqueeze(1).type(torch.bool) # batch_size, 1, seq_len

    decoder_input = tgt_padded[:, :-1] 
    decoder_label = tgt_padded[:, 1:] 
    tgt_subseq_mask = subsequence_mask(decoder_input.size(-1)) 

    return{
        "src": src_padded,
        "tgt_input": decoder_input,
        "tgt_label": decoder_label,
        "src_mask": src_mask, 
        "tgt_pad_mask": tgt_mask_pad[:, :, :-1],
        "tgt_subseq_mask": tgt_subseq_mask,
        "pad_id": pad_id 
    }