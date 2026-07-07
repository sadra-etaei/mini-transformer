import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformer import Transformer
from data_utils import build_tokenizer
from torch.cuda.amp import GradScaler
from test import evaluate_bleu, beam_search_decode
SRC_LANG , TGT_LANG = 'en' , 'de'

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SUBSET_SIZE = 30000
BATCH_SIZE = 16
VOCAB_SIZE=16000

print(f"Loading WMT 2014 and selecting a subset of {SUBSET_SIZE} examples...")
dataset = load_dataset("wmt/wmt14", "de-en")

subset_dataset = dataset['train'].shuffle(42).select(range(SUBSET_SIZE))
test_dataset = dataset['test']

print("Training BPE tokenizers on WMT subset...")
src_tokenizer = build_tokenizer(subset_dataset, SRC_LANG,VOCAB_SIZE)
tgt_tokenizer = build_tokenizer(subset_dataset, TGT_LANG,VOCAB_SIZE)

test_src_tokenizer = build_tokenizer(test_dataset, SRC_LANG,VOCAB_SIZE)
test_tgt_tokenizer = build_tokenizer(test_dataset, TGT_LANG,VOCAB_SIZE)

PAD_IDX = src_tokenizer.token_to_id("[PAD]")
BOS_IDX = tgt_tokenizer.token_to_id("[BOS]")
EOS_IDX = tgt_tokenizer.token_to_id("[EOS]")


T_PAD_IDX = test_src_tokenizer.token_to_id("[PAD]")
T_BOS_IDX = test_tgt_tokenizer.token_to_id("[BOS]")
T_EOS_IDX = test_tgt_tokenizer.token_to_id("[EOS]")


def process_batch(batch):
    src_batch, tgt_batch = [], []
    for item in batch:
        src_text = item["translation"][SRC_LANG]
        tgt_text = item["translation"][TGT_LANG]
        
        src_ids = src_tokenizer.encode(src_text).ids
        tgt_ids = [BOS_IDX] + tgt_tokenizer.encode(tgt_text).ids + [EOS_IDX]
        
        src_batch.append(torch.tensor(src_ids))
        tgt_batch.append(torch.tensor(tgt_ids))
        
    src_padded = nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_IDX)
    
    return src_padded, tgt_padded


def test_process_batch(batch):
    src_batch, tgt_batch = [], []
    for item in batch:
        src_text = item["translation"][SRC_LANG]
        tgt_text = item["translation"][TGT_LANG]
        
        src_ids = test_src_tokenizer.encode(src_text).ids
        tgt_ids = [T_BOS_IDX] + test_tgt_tokenizer.encode(tgt_text).ids + [T_EOS_IDX]
        
        src_batch.append(torch.tensor(src_ids))
        tgt_batch.append(torch.tensor(tgt_ids))
        
    src_padded = nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=PAD_IDX)
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=PAD_IDX)
    
    return src_padded, tgt_padded


def translate_text(text, model, src_tokenizer, tgt_tokenizer, device, max_len=50, beam_size=4, alpha=0.6):
    token_ids = src_tokenizer.encode(text).ids
    if len(token_ids) == 0:
        return ""

    src_tensor = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    pred_ids = beam_search_decode(
        model,
        src_tensor,
        max_len,
        BOS_IDX,
        EOS_IDX,
        PAD_IDX,
        device,
        beam_size,
        alpha,
    )

    # Drop leading BOS token if present
    if len(pred_ids) > 0 and pred_ids[0] == BOS_IDX:
        pred_ids = pred_ids[1:]

    return tgt_tokenizer.decode(pred_ids, skip_special_tokens=True)


dataloader = DataLoader(subset_dataset,BATCH_SIZE,True,collate_fn=process_batch)
testloader = DataLoader(test_dataset,BATCH_SIZE,collate_fn=test_process_batch)

model = Transformer(src_tokenizer.get_vocab_size(),tgt_tokenizer.get_vocab_size()
                    ,256,1024,8,6,5000,0.1).to(DEVICE)


optimizer = torch.optim.Adam(model.parameters(),1e-4,(0.9,0.98),1e-9)

scaler = torch.amp.GradScaler('cuda')


criterion = nn.NLLLoss(ignore_index=PAD_IDX)
EPOCHS = 5
GRAD_ACC_STEPS = 16
print("Starting training loop...")
model.train()
for epoch in range(EPOCHS):
    epoch_loss = 0 
    optimizer.zero_grad()

    for i ,(src,tgt) in enumerate(dataloader):
        src,tgt = src.to(DEVICE),tgt.to(DEVICE)

        tgt_input = tgt[:,:-1]
        tgt_label = tgt[:,1:]

        with torch.autocast('cuda'):
            probs = model(src,tgt_input,PAD_IDX,PAD_IDX)

            log_probs =  torch.log(torch.clamp(probs,1e-9))

            loss = criterion(log_probs.reshape(-1,log_probs.size(-1)),tgt_label.reshape(-1))

            loss = loss / GRAD_ACC_STEPS

        scaler.scale(loss).backward()

        epoch_loss += loss.item() * GRAD_ACC_STEPS

        if (i + 1) % GRAD_ACC_STEPS == 0 or (i + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
        if i % 10 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] | Step [{i}/{len(dataloader)}] | Loss: {loss.item() * GRAD_ACC_STEPS:.4f}")
            
    print(f"--> Epoch {epoch+1} Complete. Average Training Loss: {epoch_loss / len(dataloader):.4f}")


# bleu = evaluate_bleu(model,testloader,test_tgt_tokenizer,DEVICE,T_BOS_IDX,T_EOS_IDX,T_PAD_IDX)

# print(bleu)

sample_sentence = "This is a test sentence to translate."
translation = translate_text(sample_sentence, model, src_tokenizer, tgt_tokenizer, DEVICE)
print(f"Source: {sample_sentence}")
print(f"Translation: {translation}")