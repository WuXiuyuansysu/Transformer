import torch
import torch.nn.functional as F
from .tokenizer import load_vocab, sent2ids, ids2sent
from .utils import subsequence_mask
from .config import *
from .utils import load_model, load_state 
def greedy_decode(model, src, src_mask, max_len):
    memory = model.encode(src, src_mask)
    ys = torch.ones(1, 1).fill_(SOS_ID).type_as(src.data).long()
    for i in range(max_len - 1):
        tgt_mask = subsequence_mask(ys.size(1)).to(src.device)
        out = model.decode(memory, src_mask, ys, tgt_mask)
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.data[0]
        print(f"Step {i}, predicted id: {next_word.item()}")
        ys = torch.cat([ys, torch.ones(1, 1).type_as(src.data).fill_(next_word).long()], dim=1)
        if next_word == EOS_ID: 
            break
    return ys


def batch_beamSearch_decode(model, src, src_mask, max_len, beam_size=3, alpha=0.6): 
    batch_size = src.size(0) 
    device = src.device 
    memory = model.encode(src, src_mask)
    memory = memory.repeat_interleave(beam_size, dim=0)
    src_mask = src_mask.repeat_interleave(beam_size, dim=0)
    ys = torch.full((batch_size * beam_size, 1), SOS_ID, dtype=torch.long, device=device)
    scores = torch.full((batch_size, beam_size), -1e9, device=device)
    scores[:, 0] = 0.0
    scores = scores.view(-1) 
    done = [False] * batch_size
    for i in range(max_len - 1):
        tgt_mask = subsequence_mask(ys.size(1)).to(device)
        out = model.decode(memory, src_mask, ys, tgt_mask)
        log_probs = F.log_softmax(model.generator(out[:, -1]), dim=1) 
        curr_len = ys.size(1) + 1
        raw_next_scores = scores.unsqueeze(1) + log_probs 
        lp = ((5 + curr_len)**alpha) / ((5 + 1)**alpha) 
        rk_scores = raw_next_scores / lp 
        rk_scores = rk_scores.view(batch_size, -1) 
        topk_scores, topk_ids = torch.topk(rk_scores, beam_size, dim=1)
        beam_indices = topk_ids // TGT_VOCAB
        token_ids    = topk_ids %  TGT_VOCAB
        raw_next_scores = raw_next_scores.view(batch_size, -1)
        actual_scores = torch.gather(raw_next_scores, 1, topk_ids) 
        rows = torch.arange(batch_size, device=device).unsqueeze(1)
        parent_idx = (rows * beam_size + beam_indices).view(-1)
        ys = torch.cat([ys[parent_idx], token_ids.view(-1, 1)], dim=1)
        scores = actual_scores.view(-1)
        current_top_tokens = ys.view(batch_size, beam_size, -1)[:, 0, -1]
        for b in range(batch_size):
            if current_top_tokens[b] == EOS_ID and ys.size(1) > 12:
                done[b] = True
        if all(done):
            break
    return ys.view(batch_size, beam_size, -1)[:, 0, :]

def translate(en_sentence, device):
    src_w2i, _ = load_vocab('en')
    tgt_w2i, tgt_i2w = load_vocab('zh')
    model = load_model(device)
    model.eval()
    src_ids = sent2ids(en_sentence, src_w2i, 'en')
    src = torch.LongTensor([src_ids]).to(device)
    src_mask = (src == PAD_ID).unsqueeze(1)
    with torch.no_grad():
        out_ids = greedy_decode(model, src, src_mask, max_len=60)
    return ids2sent(out_ids[0].tolist(), tgt_i2w, 'zh')



def translate_batch(en_sentences, device, model=None, alpha=0.6, max_len=60):
    src_w2i, _ = load_vocab('en')
    tgt_w2i, tgt_i2w = load_vocab('zh')
    if model is None:
        model, _, _, _ = load_state(device)
    model.eval()
    token_ids_list = [sent2ids(s, src_w2i, 'en') for s in en_sentences]
    max_src_len = max(len(ids) for ids in token_ids_list)
    padded_ids = []
    for ids in token_ids_list:
        padding = [PAD_ID] * (max_src_len - len(ids))
        padded_ids.append(ids + padding)
    src = torch.LongTensor(padded_ids).to(device)  
    src_mask = (src == PAD_ID).unsqueeze(1).to(device)

    with torch.no_grad():
        out_ids_batch = batch_beamSearch_decode(model, src, src_mask, max_len=max_len, beam_size=5, alpha=alpha)

    results = []
    for i in range(out_ids_batch.size(0)):   
        sent_ids = out_ids_batch[i].tolist()
        results.append(ids2sent(sent_ids, tgt_i2w, 'zh'))
        
    return results

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("-" * 30)
    test_sentences = [
        "Hit me if you can. Come on.",
        "How are you ? Are you ok ?",
        "It's a challenge. God is challenging you. He's calling you a chump.",
        "you can stay with me until I find you a new place.",
        "The San Francisco Police Department said the death was ruled a homicide and an investigation is ongoing."
    ]
    
    results = translate_batch(test_sentences, device)
    # results = [translate(test_sentences[0], device)]
    print("\n--- Translation Results ---")
    for i, (en, zh) in enumerate(zip(test_sentences, results)):
        print(f"[{i+1}]")
        print(f"  EN: {en}")
        print(f"  ZH: {zh}")