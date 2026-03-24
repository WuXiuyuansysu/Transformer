import torch 
import torch.nn as nn 
from torch.utils.data import DataLoader 
from torch.utils.tensorboard import SummaryWriter
from .model.transformer import make_model 
from .dataloader import MTDataset, collate_fn 
from .utils import test_time, get_time, plot_save, load_model, load_state, save_state
from .config import * 

class LabelSmoothing(nn.Module):
    def __init__(self, size, padding_idx, smoothing=0.1):
        super(LabelSmoothing, self).__init__()
        self.criterion = nn.KLDivLoss(reduction='sum')
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist = None

    def forward(self, x, target):
        # x: (batch_size * seq_len, vocab_size)
        assert x.size(1) == self.size
        true_dist = x.data.clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0) # zero -> \sum P\log(P/Q) = 0 -> no grad
        self.true_dist = true_dist
        return self.criterion(x, true_dist.clone().detach()) 
    
def make_tgt_mask(pad_mask, subseq_mask): 
    # (B, 1, L) | (1, L, L)
    return pad_mask | subseq_mask 

def run_epoch(data_loader, model, loss_compute, device): 
     
    total_tokens = 0 
    total_loss = 0 
    tokens = 0 
    for i, batch in enumerate(data_loader): 
        test_time()
        src = batch['src'].to(device) 
        tgt_input = batch['tgt_input'].to(device) 
        tgt_label = batch['tgt_label'].to(device)
        src_mask = batch['src_mask'].to(device) 
        tgt_mask = make_tgt_mask(batch['tgt_pad_mask'], batch['tgt_subseq_mask']).to(device) 
        out = model.forward(src, tgt_input, src_mask, tgt_mask) 
        loss = loss_compute(model.generator(out), tgt_label, batch['pad_id']) 
        
        total_loss += loss 
        total_tokens += (tgt_label != batch['pad_id']).sum().item()
        elapsed = test_time()
        if i % 100 == 0:
            print(f"Epoch Step: {i}; Loss: {loss:.4f}; Take Time: {elapsed} ")
        # if i == 1800:
        #     break 


def train(resume=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPTS_DIR, exist_ok=True)
    writer = SummaryWriter(log_dir=LOG_DIR)
    time_name = get_time()
    train_dataset = MTDataset(TRAIN_EN_CLEAN, 'en', TRAIN_ZH_CLEAN, 'zh')
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        collate_fn=collate_fn
    )

    src_vocab_size = len(train_dataset.src_w2i)
    tgt_vocab_size = len(train_dataset.tgt_w2i)
    
    if resume:
        model, optimizer, start_epoch, global_step = load_state(device) 
        for param_group in optimizer.param_groups:
            param_group['lr'] = 1e-6
    else:
        model = make_model(src_vocab_size, tgt_vocab_size, N=6).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9)
        start_epoch = 0 
        global_step = 0
    criterion = LabelSmoothing(size=tgt_vocab_size, padding_idx=0, smoothing=0.1).to(device)
    for epoch in range(start_epoch, start_epoch+10):
        model.train()
        def loss_compute(x, y, pad_id):
            nonlocal global_step
            loss = criterion(x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if global_step % 10 == 0:
                writer.add_scalar("Loss/train", loss.item(), global_step)
            global_step += 1
            return loss.item()

        run_epoch(train_loader, model, loss_compute, device)

        state_name = f"{time_name}_{epoch}.pt"
        save_state(model, optimizer, epoch, global_step, state_name)

    writer.close() 


def convert_old2new():
    model = load_model("cpu") 
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9) 
    state = {
        'epoch': 9,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'global_step': 9*7813
    }
    save_path = os.path.join(CKPTS_DIR, f"{get_time()}_9.pt")
    torch.save(state, save_path)

if __name__ == "__main__":
    train() 
    # convert_old2new()