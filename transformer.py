import torch
import torch.nn.functional as F
import torch.nn as nn
import math


class ScaledDotProductAttn(nn.Module):
    def __init__(self):
        super(ScaledDotProductAttn,self).__init__()
    def forward(self,Q,K,V,mask=None):
        d_k = Q.size(-1)

        attn = torch.matmul(Q,K.transpose(-2,-1)) / math.sqrt(d_k)


        if mask is not None :
            attn = attn.masked_fill(mask== 0,-1e-9)

        attn = F.softmax(attn,dim=-1)


        output = torch.matmul(attn,V)

        return output,attn
    


class MultiHeadAttn(nn.Module):
    def __init__(self,d_model,n_heads):
        super(MultiHeadAttn,self).__init__()

        assert d_model % n_heads == 0 , "model dimension must be divisible by number of heads "

        self.d_model = d_model 
        self.n_heads = n_heads
        self.d_k = self.d_model // self.n_heads

        self.W_q = nn.Linear(self.d_model,self.d_model)
        self.W_k = nn.Linear(self.d_model,self.d_model)
        self.W_v = nn.Linear(self.d_model,self.d_model)
        self.W_o = nn.Linear(self.d_model,self.d_model)


        self.attention = ScaledDotProductAttn()
        

    def forward(self,Q,K,V,mask=None):
        batch_size = Q.size(0)


        Q = self.W_q(Q) # Shape: [Batch, Q_Len, D_Model]
        K = self.W_k(K)   # Shape: [Batch, K_Len, D_Model]
        V = self.W_v(V) # Shape: [Batch, K_Len, D_Model]
    
        # 2. Reshape to isolate heads without transposing yet
        # Shape becomes: [Batch, Seq_Len, Heads, D_k]
        Q = Q.view(batch_size, -1, self.n_heads, self.d_k)
        K = K.view(batch_size, -1, self.n_heads, self.d_k)
        V = V.view(batch_size, -1, self.n_heads, self.d_k)
    
        # 3. Scaled Dot-Product Attention using einsum
        # b = batch, q = query_len, k = key_len, h = heads, d = d_k
        # Q * K^T -> Shape: [Batch, Heads, Q_Len, K_Len]
        scores = torch.einsum('b q h d, b k h d -> b h q k', Q, K) / math.sqrt(self.d_k)
    
        if mask is not None:
            # Ensure mask is broadcastable to [Batch, Heads, Q_Len, K_Len]
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attention = F.softmax(scores, dim=-1)
    
        # 4. Multiply by Values
        # Attention * V -> Shape: [Batch, Q_Len, Heads, D_k]
        out = torch.einsum('b h q k, b k h d -> b q h d', attention, V)
    
        # 5. Flatten Heads
        # Memory is contiguous and safely flattened to [Batch, Q_Len, D_Model]
        out = out.contiguous().view(batch_size, -1, self.n_heads * self.d_k)
    
        return self.W_o(out)
    

class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff,dropout_rate=0.1):
        super(FeedForward,self).__init__()

        self.d_model = d_model
        self.Linear1 = nn.Linear(d_model,d_ff)
        self.Linear2 = nn.Linear(d_ff,d_model)
        self.dropout = nn.Dropout(p=dropout_rate)


    def forward(self,x):
        return self.Linear2(self.dropout(F.relu(self.Linear1(x))))
    


class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=5000):
        super(PositionalEncoding,self).__init__()

        pe = torch.zeros(max_len,d_model)

        position = torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)

        exp_term = torch.exp(torch.arange(0,d_model,2).float() * (-math.log(10000) / d_model))

        pe[:, 0::2] = torch.sin(position*exp_term)
        pe[:, 1::2] = torch.cos(position*exp_term)

        pe = pe.unsqueeze(0)

        self.register_buffer('pe',pe)

    def forward(self,x):
        return x + self.pe[:, :x.size(1) , :]
    


class EncoderLayer(nn.Module):
    def __init__(self,d_model,d_ff,n_heads,dropout_rate=0.1):
        super(EncoderLayer,self).__init__()
        
        self.attn = MultiHeadAttn(d_model,n_heads)

        self.ff = FeedForward(d_model,d_ff,dropout_rate)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout_rate)


    def forward(self,x,mask):

        attn_output = self.attn(x,x,x,mask)
        x = self.norm1(x + self.dropout(attn_output))

        ff_out = self.ff(x)

        x = self.norm2(x + self.dropout(ff_out))

        return x


class DecoderLayer(nn.Module):
    def __init__(self,d_model,d_ff,n_heads,dropout_rate=0.1):
        super(DecoderLayer,self).__init__()

        self.attn = MultiHeadAttn(d_model,n_heads)
        self.cross_attn = MultiHeadAttn(d_model,n_heads)
        self.ff = FeedForward(d_model,d_ff,dropout_rate)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)


        self.dropout = nn.Dropout(dropout_rate)


    def forward(self,x,encoder_output,src_mask,tgt_mask):
        attn_output = self.attn(x,x,x,tgt_mask)

        x = self.norm1(x + self.dropout(attn_output))

        cross_attn_output = self.cross_attn(x,encoder_output,encoder_output,src_mask)

        x = self.norm2(x + self.dropout(cross_attn_output))

        ff_out = self.ff(x)

        x = self.norm3(x + self.dropout(ff_out))
        return x 



class Transformer(nn.Module):
    def __init__(self,src_vocab_size,tgt_vocab_size,d_model=528,
                 d_ff=2048,n_heads=8,n_layers=6,max_len=5000,dropout_rate=0.1):
        super(Transformer,self).__init__()
        self.d_model = d_model
        self.src_embeds = nn.Embedding(src_vocab_size,d_model)
        self.tgt_embeds = nn.Embedding(tgt_vocab_size,d_model)

        self.pos_encode = PositionalEncoding(d_model,max_len)


        self.encoder_layers = nn.ModuleList(EncoderLayer(d_model,d_ff,n_heads,dropout_rate) for i in range(n_layers))
        self.decoder_layers = nn.ModuleList(DecoderLayer(d_model,d_ff,n_heads,dropout_rate) for i in range(n_layers))

        self.fc_out = nn.Linear(d_model,tgt_vocab_size)
        self.dropout = nn.Dropout(dropout_rate)



    def create_src_mask(self,src,pad_id):
        src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)
        return src_mask
    
    def create_tgt_mask(self,target,pad_id):

        batch_size,seq_len = target.size()

        target_pad_mask = (target != pad_id).unsqueeze(1).unsqueeze(2)

        target_sub_mask = torch.tril(torch.ones((seq_len,seq_len),device=target.device)).bool()
        target_mask = target_pad_mask & target_sub_mask

        return target_mask
    

    def forward(self,src,tgt,src_pad_id=0,tgt_pad_id=0):

        src_mask = self.create_src_mask(src,src_pad_id)
        tgt_mask = self.create_tgt_mask(tgt,tgt_pad_id)

        enc_output = self.dropout(self.pos_encode(self.src_embeds(src) *math.sqrt(self.d_model)))

        for l in self.encoder_layers:
            enc_output = l(enc_output,src_mask)

        dec_output = self.dropout(self.pos_encode(self.tgt_embeds(tgt) * math.sqrt(self.d_model)))

        for l in self.decoder_layers :
            dec_output = l(dec_output,enc_output,src_mask,tgt_mask)


        logits = self.fc_out(dec_output)

        probs = F.softmax(logits,-1)

        return probs
    



    