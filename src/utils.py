import matplotlib.pyplot as plt
import numpy as np 
import os 
from typing import Union
import datetime
import torch
from pathlib import Path
from .config import *

def get_time():
    return datetime.datetime.now().strftime("%m-%d-%H-%M-%S")

def test_time() -> str: 
    if not hasattr(test_time, "start_time"):
        test_time.start_time = None 
    if test_time.start_time is None: 
        test_time.start_time = datetime.datetime.now() 
        return None 
    cost_time = datetime.datetime.now() - test_time.start_time 
    test_time.start_time = None 
    return f"{cost_time.total_seconds():.3f}"
    

def plot_save(datas: list[Union[list, np.ndarray]], labels: list[str], x_label: str, y_label: str, figs_dir: str, fig_title: str) -> None:
    plt.figure()
    for data, label in zip(datas, labels):
        plt.plot(data, label=label) 
    plt.legend()
    plt.title(f"{fig_title}")
    plt.xlabel(f"{x_label}")
    plt.ylabel(f"{y_label}")
    img_path = os.path.join(figs_dir, f"{fig_title}-{get_time()}.png")
    plt.savefig(img_path, dpi=300)
    print(f"{fig_title} curve saved to: {img_path}")
    plt.close() 

def subsequence_mask(size): 
    submask = np.triu(np.ones((1, size, size)), k=1).astype('uint8') # True: block; False: not_block
    return torch.from_numpy(submask) == 1 

def load_model(device: str, model_name: str=None, src_vocab :int=SRC_VOCAB, tgt_vocab :int=TGT_VOCAB):
    from .model.transformer import make_model
    if model_name is None:
        files = Path(CKPTS_DIR).glob("*.pt")
        model_path = str(max(files, key=lambda x: x.stat().st_mtime)) 
    else:
        model_path = model_path = os.path.join(CKPTS_DIR, model_name)
    print(f"Loading {model_name}") 
    model = make_model(src_vocab, tgt_vocab).to(device) 
    model.load_state_dict(torch.load(model_path, map_location=device)) 
    return model 

def load_state(device: str, state_name: str=None, src_vocab :int=SRC_VOCAB, tgt_vocab :int=TGT_VOCAB):
    from .model.transformer import make_model
    if state_name is None:
        files = Path(CKPTS_DIR).glob("*.pt")
        state_path = str(max(files, key=lambda x: x.stat().st_mtime))
    else:
        state_path = os.path.join(CKPTS_DIR, state_name)
    ckpt = torch.load(state_path)
    model = make_model(src_vocab, tgt_vocab).to(device) 
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9) 
    
    model.load_state_dict(ckpt['state_dict'])
    optimizer.load_state_dict(ckpt['optimizer'])
    start_epoch = ckpt['epoch'] + 1 
    global_step = ckpt['global_step'] 
    print(f"Loaded Successfully: {state_path}")
    return model, optimizer, start_epoch, global_step 

def save_state(model, optimizer, finish_epoch, global_step, state_name):
    state = {
        'epoch': finish_epoch,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'global_step': global_step
    }
    state_path = os.path.join(CKPTS_DIR, state_name) 
    torch.save(state, state_path)  
    print(f"Save Successfully: {state_path}")  
