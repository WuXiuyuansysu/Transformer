import os
from pathlib import Path
# src: en, tgt: zh
ROOT_DIR = Path(__file__).resolve().parent.parent 
DATA_DIR = os.path.join(ROOT_DIR, 'data')
PROCESSED_DIR = os.path.join(DATA_DIR, 'procd')
RAW_DIR = os.path.join(DATA_DIR, 'raw') 
TEMP_PATH = os.path.join(DATA_DIR, 'temp')

TRAIN_EN_CLEAN = os.path.join(PROCESSED_DIR, 'train-500k.en')
TRAIN_ZH_CLEAN = os.path.join(PROCESSED_DIR, 'train-500k.zh')
TEST_EN_RAW = os.path.join(RAW_DIR, 'opus.en-zh-test.en')
TEST_ZH_RAW = os.path.join(RAW_DIR, 'opus.en-zh-test.zh')
VOCAB_EN_W2I = os.path.join(PROCESSED_DIR, 'vocab-en-w2i.json')
VOCAB_EN_I2W = os.path.join(PROCESSED_DIR, 'vocab-en-i2w.json')
VOCAB_ZH_W2I = os.path.join(PROCESSED_DIR, 'vocab-zh-w2i.json')
VOCAB_ZH_I2W = os.path.join(PROCESSED_DIR, 'vocab-zh-i2w.json')

CKPTS_DIR = os.path.join(ROOT_DIR, 'ckpts')
LOG_DIR = os.path.join(CKPTS_DIR, "logs")

BATCH_SIZE = 64
VOCAB_SIZE_LIMIT = 15000 
SRC_VOCAB = VOCAB_SIZE_LIMIT
TGT_VOCAB = VOCAB_SIZE_LIMIT
PAD_ID = 0 
UNK_ID = 1
SOS_ID = 2
EOS_ID = 3  