import torch
from tqdm import tqdm
from sacrebleu.metrics import BLEU
from .translate import translate_batch
from .config import *

def calculate_bleu(test_en_path, test_zh_path, device, batch_size=32):
    with open(test_en_path, 'r', encoding='utf-8') as f:
        src_sentences = [line.strip() for line in f.readlines()]
    with open(test_zh_path, 'r', encoding='utf-8') as f:
        ref_sentences = [line.strip() for line in f.readlines()]
    print(f"Total test samples: {len(src_sentences)}")
    hypotheses = []
    references = []
    from .utils import load_state 
    model, _, _, _ = load_state(device)

    for i in tqdm(range(0, len(src_sentences), batch_size), desc="Translating"):
        batch_en = src_sentences[i : i + batch_size]
        batch_zh_ref = ref_sentences[i : i + batch_size]
        
        batch_outputs = translate_batch(batch_en, device, model=model, alpha=0.6)
        hypotheses.extend(batch_outputs)
        references.extend(batch_zh_ref)
    hyp_ids = [" ".join(list(s.replace(" ", ""))) for s in hypotheses]
    ref_ids = [" ".join(list(s.replace(" ", ""))) for s in references]

    bleu = BLEU(tokenize='zh')
    result = bleu.corpus_score(hyp_ids, [ref_ids])

    print("\n" + "="*30)
    print(f"BLEU Score: {result.score:.2f}")
    print(f"Details: {result}")
    print("="*30)
    
    return result.score


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # test_en = "data/raw/wmt17_test.en" 
    # test_zh = "data/raw/wmt17_test.zh"
    test_en = TEST_EN_RAW 
    test_zh = TEST_ZH_RAW 
    
    calculate_bleu(test_en, test_zh, device, batch_size=BATCH_SIZE)