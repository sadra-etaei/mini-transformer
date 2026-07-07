import torch
import torch.nn.functional as F
import sacrebleu
import tqdm


def beam_search_decode(model, src, max_len, start_idx, end_idx, pad_idx, device, beam_size=4, alpha=0.6):
    """
    Generates a target sequence using a length-penalized Beam Search.
    Assumes src shape is [1, src_len]
    """
    model.eval()
    
    # Each item in the beam list: (cumulative_log_prob, sequence_tensor, is_finished)
    start_tensor = torch.tensor([[start_idx]], dtype=torch.long, device=device)
    beams = [(0.0, start_tensor, False)]
    
    with torch.no_grad():
        for _ in range(max_len):
            candidates = []
            all_finished = True
            
            for log_prob, tgt, finished in beams:
                if finished:
                    # If a beam hit <eos> in a previous step, preserve it without expansion
                    candidates.append((log_prob, tgt, True))
                    continue
                
                all_finished = False
                
                # Forward pass through your Transformer architecture
                output = model(src, tgt, pad_idx, pad_idx)
                logits = output[:, -1, :] # Shape: [1, vocab_size]
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0) # Shape: [vocab_size]
                
                # Optimization: Only look at top K candidates instead of the whole vocab matrix
                topk_log_probs, topk_ids = torch.topk(log_probs, k=beam_size)
                
                for next_prob, next_id in zip(topk_log_probs, topk_ids):
                    next_token = next_id.item()
                    new_log_prob = log_prob + next_prob.item()
                    new_tgt = torch.cat([tgt, torch.tensor([[next_token]], device=device)], dim=1)
                    
                    is_eos = (next_token == end_idx)
                    candidates.append((new_log_prob, new_tgt, is_eos))
            
            # If every single tracked beam has reached <eos>, wrap up early
            if all_finished:
                break
            
            # Length Penalty function to normalize scores across varying sequence lengths
            # Standard Google NMT formulation prevents short-sentence bias
            def get_penalized_score(candidate):
                c_log_prob, c_tgt, _ = candidate
                length = c_tgt.size(1) - 1 # Exclude the initial <sos> token
                penalty = ((5 + length) / 6) ** alpha
                return c_log_prob / penalty
            
            # Sort all expanded candidates by their penalized score in descending order
            candidates.sort(key=get_penalized_score, reverse=True)
            
            # Select the top B candidates to form the next generation pool
            beams = candidates[:beam_size]
            
    # Extract the sequence tensor from the absolute highest scoring beam
    best_tgt = beams[0][1]
    
    # Strip the batch dimension and drop the leading <sos> token
    return best_tgt.squeeze(0)[1:].tolist()



def evaluate_bleu(model, dataloader, tokenizer, device, start_idx, end_idx, pad_idx, max_len=50):
    model.eval()
    hypotheses = []
    references = []
    
    # Process sample-by-sample for clean autoregressive generation
    print("Generating predictions for BLEU evaluation...")
    for batch in tqdm.tqdm(dataloader):
        # Depending on your dataloader layout, separate your sources and targets
        # Assuming batch yields (src, tgt) with shape [batch_size, seq_len]
        src_batch, tgt_batch = batch
        src_batch = src_batch.to(device)
        
        for i in range(src_batch.size(0)):
            # Isolate a single sample
            src_sample = src_batch[i].unsqueeze(0) # Shape: [1, src_len]
            ground_truth_ids = tgt_batch[i].tolist()
            
            # 1. Generate token IDs using greedy search
            predicted_ids = beam_search_decode(
                model, src_sample, max_len, start_idx, end_idx, pad_idx, device,4,0.6
            )
            
            # 2. Convert Token IDs back to raw strings (ignoring special tokens)
            # Modify 'vocab.lookup_tokens' or 'tokenizer.decode' to match your setup
            pred_tokens = tokenizer.decode(predicted_ids)
            ref_tokens = tokenizer.decode(ground_truth_ids)
            
            # Filter out structural tokens like padding, start, and end for clean evaluation
            special_tokens = {
                    tokenizer.id_to_token(start_idx),
                    tokenizer.id_to_token(end_idx),
                    tokenizer.id_to_token(pad_idx)
            }
            pred_string = " ".join([t for t in pred_tokens if t not in special_tokens])
            ref_string = " ".join([t for t in ref_tokens if t not in special_tokens])
            
            hypotheses.append(pred_string)
            references.append(ref_string)
            
    # 3. Calculate SacreBLEU
    # SacreBLEU expects a list of system outputs and a list of lists for references
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    
    print("\n--- Evaluation Results ---")
    print(f"SacreBLEU Score: {bleu.score:.2f}")
    print(f"Details: {bleu.signature}")
    
    # Print a quick sanity check sample
    print("\nSample Translation:")
    print(f"Ref:  {references[0]}")
    print(f"Pred: {hypotheses[0]}")
    
    return bleu.score