import os
import json
import collections
from typing import List, Dict, Tuple
import jieba
import nltk 
from nltk.tokenize import word_tokenize 
# from .utils import *
from .config import *  

PAD_TOKEN = "<PAD>" 
UNK_TOKEN = "<UNK>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>" 
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN] 
def build_vocab(sents: List[str], lang: str) -> Tuple[Dict[str, int], Dict[str, int]]: 
    token_counts = collections.Counter()
    all_tokens = [] 
    for sent in sents:
        if lang == 'zh': 
            tokens = list(jieba.cut(sent, cut_all=False)) 
        else: 
            sent_low = sent.lower() 
            tokens = word_tokenize(sent_low) 
        all_tokens.extend(tokens) 
    token_counts.update(all_tokens) 
    word2id = {token: i+len(SPECIAL_TOKENS) 
               for i, (token, count) in enumerate(token_counts.most_common(VOCAB_SIZE_LIMIT - len(SPECIAL_TOKENS)))} 
    for i, token in enumerate(SPECIAL_TOKENS):
        word2id[token] = i 
    id2word = {id: word for word, id in word2id.items()} 
    return word2id, id2word 

def save_vocab(word2id: Dict[str, int], id2word: Dict[int, str], lang: str) -> None:
    id2word_strkey = {str(k): v for k, v in id2word.items()}
    if lang == 'en': 
        with open(VOCAB_EN_W2I, 'w', encoding='utf-8') as f:
            json.dump(word2id, f, ensure_ascii=False, indent=4) 
        with open(VOCAB_EN_I2W, 'w', encoding='utf-8') as f: 
            json.dump(id2word_strkey, f, ensure_ascii=False, indent=4) 
    if lang == 'zh': 
        with open(VOCAB_ZH_W2I, 'w', encoding='utf-8') as f:
            json.dump(word2id, f, ensure_ascii=False, indent=4) 
        with open(VOCAB_ZH_I2W, 'w', encoding='utf-8') as f: 
            json.dump(id2word_strkey, f, ensure_ascii=False, indent=4) 

def load_vocab(lang: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    if lang == 'en':
        with open(VOCAB_EN_W2I, 'r', encoding='utf-8') as f:
            word2id = json.load(f)
        with open(VOCAB_EN_I2W, 'r', encoding='utf-8') as f:
            id2word_str_key = json.load(f)
    if lang == 'zh': 
        with open(VOCAB_ZH_W2I, 'r', encoding='utf-8') as f:
            word2id = json.load(f)
        with open(VOCAB_ZH_I2W, 'r', encoding='utf-8') as f:
            id2word_str_key = json.load(f)  
    id2word = {int(k): v for k, v in id2word_str_key.items()}
    return word2id, id2word


def sent2ids(sent: str, word2id: Dict[str, int], lang: str) -> list[int]:
    if lang == 'zh': 
        tokens = list(jieba.cut(sent, cut_all=False)) 
    else: 
        sent_low = sent.lower() 
        tokens = word_tokenize(sent_low) 
    unk_id = word2id[UNK_TOKEN]
    ids = [word2id.get(token, unk_id) for token in tokens]
    
    # TGT
    if lang == 'zh':
        ids = [word2id[SOS_TOKEN]] + ids + [word2id[EOS_TOKEN]]
    # SRC
    if lang == 'en':
        ids = ids + [word2id[EOS_TOKEN]]

    return ids

def ids2sent(ids: List[int], id2word: Dict[int, str], lang: str) -> str:
    tokens = [id2word.get(i, UNK_TOKEN) for i in ids]
    filtered_tokens = []  
    drop_tokens = {SOS_TOKEN, PAD_TOKEN}
    for token in tokens:
        if token == EOS_TOKEN:
            break
        if token not in drop_tokens:
            filtered_tokens.append(token)
    if lang == 'zh':
        sentence = "".join(filtered_tokens)
    else:
        sentence = " ".join(filtered_tokens)
    return sentence

def build_save_voc():
    with open(TRAIN_EN_CLEAN, 'r', encoding='utf-8') as f: 
        en_sents = [l.strip() for l in f] 
    with open(TRAIN_ZH_CLEAN, 'r', encoding='utf-8') as f:
        zh_sents = [l.strip() for l in f]
    en_w2i, en_i2w = build_vocab(en_sents, 'en') 
    save_vocab(en_w2i, en_i2w, 'en') 
    zh_w2i, zh_i2w = build_vocab(zh_sents, 'zh') 
    save_vocab(zh_w2i, zh_i2w, 'zh') 

def main():
    # build_save_voc()
    zh_w2i, zh_i2w = load_vocab('zh') 
    sent = "我不想努力了" 
    print(sent2ids(sent, zh_w2i, 'zh'))
    ids = [114]
    print(ids2sent(ids, zh_i2w, 'zh'))


if __name__ == "__main__":
    main()

    # print(cum_sum[3000], cum_sum[5000], cum_sum[7500], cum_sum[10000], cum_sum[15000], cum_sum[20000])
    # 0.9020855800410428 0.9369612078300646 0.9575217237092193 0.9683494832273188 0.9793803282088802 0.98489643136392
    # 0.9347958525395496 0.9569508963714998 0.9706987077652861 0.9781524214368765 0.9859398162616055 0.9899018430237213
