import torch
import torch.nn as nn
import math
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, alpha = 1, need_res = True, need_norm = True):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        assert self.head_dim * nhead == d_model, "d_model must be divisible by nhead"
        
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)
        self.alpha = alpha
        self.need_res = need_res
        self.need_norm = need_norm
        if need_norm == True:
            self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, query, key, value, mask = None):  # x: (B, L, D)
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)
        
        # (B,L,D) -> (B, L, H, D) ->  (B, H, L, D)
        Q = Q.view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
                
        # scores:(B,H,L,L)   mask: (B,1,L,L)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))  # casual mask
        
        if self.alpha == 1:
            attention = torch.softmax(scores, dim=-1)
            
        out = torch.matmul(attention, V)   # (B, H, L, L) * (B, H, L, D) -> (B, H, L, D)
        
        # Reshape and pass through final linear layer
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)  # (B, H, L, D) -> (B, L, D)
        out = self.fc_out(out)  # (B, L, D) -> (B, L, D)
        if self.need_res == True:
            out = query + out
        if self.need_norm == True:
            out = self.layer_norm(out)
        return out

def generate_causal_mask(seq_len):
    mask = torch.tril(torch.ones(seq_len, seq_len)).bool()  
    return mask

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        assert max_len % 2 == 0, "max_len % 2 must be 0"
        
        pe = torch.zeros(max_len, d_model)  # pe: (L, D)
        position = torch.arange(0, max_len).unsqueeze(1).float()  # pos: (L, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))  # 1/10000^(2i/d): (D/2, )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # pe: (L, D) -> (1, L, D)
        self.register_buffer('pe', pe)

    def forward(self, x):   # x: (B, L, D)
        return x + self.pe[:, :x.size(1)]

class FeedForward(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout=0.1, need_res = True, need_norm = True):
        super(FeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.need_res = need_res
        self.need_norm = need_norm
        if need_norm == True:
            self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        out =  self.dropout(self.fc2(torch.relu(self.fc1(x))))
        if self.need_res == True:
            out = x + out
        if self.need_norm == True:
            out = self.layer_norm(out)
        return out
    
    def return_activation(self, x):
        activation = torch.relu(self.fc1(x))
        return activation
         

class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, hidden_dim, dropout=0.1, alpha = 1):
        super(DecoderOnlyTransformer, self).__init__()
        
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        self.layers = nn.ModuleList([
            nn.ModuleList([
                MultiHeadAttention(d_model, nhead, alpha),
                FeedForward(d_model, hidden_dim, dropout)
            ]) for _ in range(num_layers)
        ])
        
        self.fc_out = nn.Linear(d_model, vocab_size-1)
        
    def forward(self, tgt):  # tgt: (B,L,A)
        x = self.embedding(tgt)  # (B,L,A) -> (B,L,D)
        x = self.pos_encoder(x)  
        
        seq_len = tgt.size(1)
        causal_mask = generate_causal_mask(seq_len).to(tgt.device)

        for attn, ff in self.layers:
            x = attn(x, x, x, causal_mask)  
            x = ff(x)  

        output = self.fc_out(x) 
        return output
    
    def return_activation(self, tgt):
        x = self.embedding(tgt)  # (B,L,A) -> (B,L,D)
        x = self.pos_encoder(x) 

        seq_len = tgt.size(1)
        causal_mask = generate_causal_mask(seq_len).to(tgt.device)

        num_layers = len(self.layers)
        batch_size = tgt.size(0)
        num_activation = self.d_model*4
        result_activation = torch.ones((num_layers, batch_size, seq_len, num_activation))
        i = 0
        for attn, ff in self.layers:
            x = attn(x, x, x, causal_mask)
            temp_activation = ff.return_activation(x)  # (B, L, D*4)
            result_activation[i] = temp_activation
            i += 1
            x = ff(x)
        return result_activation
            
    
class Part_Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, hidden_dim, dropout=0.1, mode = 'Attention_main'):
        super(Part_Transformer, self).__init__()
        
        self.mode = mode
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        if mode == 'Attention_main':
            self.attention_layers = nn.ModuleList([
                MultiHeadAttention(d_model, nhead) for _ in range(num_layers)])
            self.ffn = FeedForward(d_model, hidden_dim, dropout)
        elif mode == 'Attention_only':
            self.attention_layers = nn.ModuleList([
                MultiHeadAttention(d_model, nhead) for _ in range(num_layers)])
        elif mode == 'FFN_main':
            self.attention_layer = MultiHeadAttention(d_model, nhead)
            self.ffn_layers = nn.ModuleList([
                FeedForward(d_model, hidden_dim, dropout) for _ in range(num_layers)])
        elif mode == 'FFN_only':
            self.ffn_layers = nn.ModuleList([
                FeedForward(d_model, hidden_dim, dropout) for _ in range(num_layers)])
        
        self.fc_out = nn.Linear(d_model, vocab_size-1)
        
    def forward(self, tgt):  # tgt: (B,L,A)
        x = self.embedding(tgt)  # (B,L,A) -> (B,L,D)
        x = self.pos_encoder(x)  
        
        seq_len = tgt.size(1)
        causal_mask = generate_causal_mask(seq_len).to(tgt.device)

        if self.mode == 'Attention_main':
            for attn in self.attention_layers:
                x = attn(x, x, x, causal_mask)
                x = self.ffn(x)
        elif self.mode == 'Attention_only':
            for attn in self.attention_layers:
                x = attn(x, x, x, causal_mask)  
        elif self.mode == 'FFN_main':
            x = self.attention_layer(x, x, x, causal_mask)
            for ffn in self.ffn_layers:
                x = ffn(x)
        elif self.mode == 'FFN_only':
            for ffn in self.ffn_layers:
                x = ffn(x)
        output = self.fc_out(x)  # (B,L,A-1)
        return output


class WeightedMLA(nn.Module):
    def __init__(self, d_model, nhead, mode = None, need_res = True, need_norm = True):
        super(WeightedMLA, self).__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        assert self.head_dim * nhead == d_model, "d_model must be divisible by nhead"
        
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)
        self.mode = mode
        self.need_res = need_res
        self.need_norm = need_norm
        self.num_path = nhead
        if need_res == True:
            self.num_path += 1
        if need_norm == True:
            self.layer_norm = nn.LayerNorm(d_model)
        if mode == 'dynamic':
            self.gate_model = nn.Sequential(
                nn.Linear(d_model, d_model), 
                nn.ReLU(),
                nn.Linear(d_model, self.num_path) 
            )

    def forward(self, query, key, value, mask = None):  # x: (B, L, D)
        batch_size = query.size(0)
        length = query.size(1)

        # Linear projections
        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)
        
        # (B,L,D) -> (B, L, H, D) ->  (B, H, L, D)
        Q = Q.view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.nhead, self.head_dim).transpose(1, 2)
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)        
        # scores:(B,H,L,L)   mask: (B,1,L,L)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attention = torch.softmax(scores, dim=-1)
        
        if self.mode == None:
            weight = None
            out = torch.matmul(attention, V)   # (B, H, L, L) * (B, H, L, D) -> (B, H, L, D)
            out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)  # (B, H, L, D) -> (B, L, D)
            out = self.fc_out(out)  # (B, L, D) -> (B, L, D)
            if self.need_res == True:
                out = query + out
        else:
            if self.mode == 'dynamic':
                weight = self.gate_model(query)  # x: (B, L, D) ->（B, L, num_path）

            weight = F.softmax(weight, dim=-1)  # (B, L, num_path)
            weight_head = weight[:, :, :self.nhead].transpose(1, 2).unsqueeze(-1)  # (B, L, H) -> (B, H, L) -> (B, H, L, 1)
            out = torch.matmul(attention, V)   # (B, H, L, L) * (B, H, L, D) -> (B, H, L, D)
            out = out * weight_head  # (B, H, L, D) * (B, H, L, 1)
            out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)  # (B, H, L, D) -> (B, L, D)
            out = self.fc_out(out)  # (B, L, D) -> (B, L, D)

            if self.need_res == True:
                weight_res = weight[:, :, -1] # （B, L）
                scaled_query = query * weight_res.unsqueeze(-1) # （B, L, D）* （B, L, 1）
                out = scaled_query + out
        
        if self.need_norm == True:
                out = self.layer_norm(out)
        
        return out, weight

class AoT(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, hidden_dim, dropout=0.1, weight_mode = None, 
                 need_res = True, need_norm = None, need_FFN = False):
        super(AoT, self).__init__()
        
        self.mode = weight_mode
        self.need_res = need_res
        self.need_norm = need_norm
        self.need_FFN = need_FFN

        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.attention_layers = nn.ModuleList([
                WeightedMLA(d_model, nhead, weight_mode, need_res, need_norm) for _ in range(num_layers)])
        if need_FFN == True:
            self.ffn_layers = self.ffn_layers = nn.ModuleList([
                FeedForward(d_model, hidden_dim, dropout, need_res, need_norm) for _ in range(num_layers)])
 
        self.fc_out = nn.Linear(d_model, vocab_size-1)
        
    def forward(self, tgt):  # tgt: (B,L,A)
        x = self.embedding(tgt)  # (B,L,A) -> (B,L,D)
        x = self.pos_encoder(x) 
        
        seq_len = tgt.size(1)
        causal_mask = generate_causal_mask(seq_len).to(tgt.device)

        for i in range(len(self.attention_layers)):
            x, _ = self.attention_layers[i](x,x,x, causal_mask)
            if self.need_FFN == True:
                x = self.ffn_layers[i](x)
        
        output = self.fc_out(x)  # (B,L,A-1)
        return output


    def return_weight(self, tgt): # 
        x = self.embedding(tgt)  # (B,L,A) -> (B,L,D)
        x = self.pos_encoder(x)  
        
        seq_len = tgt.size(1)
        causal_mask = generate_causal_mask(seq_len).to(tgt.device)
        weight = None
        if self.mode == 'dynamic':
            num_paths = self.nhead
            if self.need_res == True:
                num_paths += 1
            batch_size = x.size(0)
            length = x.size(1)
            weight = torch.zeros(self.num_layers, batch_size, length, num_paths)  # (layers, B, L, num_path)

        for i in range(len(self.attention_layers)):
            x, temp_weight = self.attention_layers[i](x,x,x, causal_mask)  # temp_weight: (B, L, num_path)
            weight[i] = temp_weight
            if self.need_FFN == True:
                x = self.ffn_layers[i](x)
        
        return weight


class GRU(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, hidden_dim, dropout=0.1):
        super(GRU, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model)  
        self.dropout = nn.Dropout(dropout)
        
        self.gru = nn.GRU(
            input_size = d_model,
            hidden_size = hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc_out = nn.Linear(hidden_dim, vocab_size-1)
    
    def forward(self, tgt, hidden=None):
        """
        tgt: (B, L) 
        hidden: (num_layers, B, d_model)
        """
        x = self.embedding(tgt)  # (B, L) -> (B, L, d_model)
        x = self.dropout(x)
        output, hidden = self.gru(x, hidden)  # output: (B, L, hidden_size), hidden: (layers, B, hidden_size)
        output = self.fc_out(output)  # (B, L, vocab_size-1)
        
        return output
    
class LSTM(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, hidden_dim, dropout=0.1):
        super(LSTM, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model) 
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size= hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc_out = nn.Linear(hidden_dim, vocab_size-1)
    
    def forward(self, tgt, hidden=None):
        """
        tgt: (B, L) 
        hidden: (h_0, c_0) 
        """
        x = self.embedding(tgt)  # (B, L) -> (B, L, d_model)
        x = self.dropout(x)
        
        if hidden is None:
            output, (hidden_state, cell_state) = self.lstm(x)
        else:
            output, (hidden_state, cell_state) = self.lstm(x, hidden)
        
        output = self.fc_out(output)  # (B, L, vocab_size-1)
        
        return output
