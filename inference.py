import itertools
import torch
import torch.nn.functional as F
import numpy as np
from models import DecoderOnlyTransformer, GRU, LSTM, Part_Transformer, AoT


def generate_text(model, start_sequence, char_to_idx, idx_to_char, max_len, temperature=1.0, sample = 'max'):
    model.eval() 
    
    input_seq = [char_to_idx[char] for char in start_sequence]
    input_tensor = torch.tensor(input_seq).unsqueeze(0) 
    generated_sequence = start_sequence 
    
    for _ in range(max_len): 
        with torch.no_grad():
            logits = model(input_tensor)  
            logits = logits.squeeze(0)  
        
        last_logits = logits[-1, :] / temperature  
        print(last_logits)
        probs = F.softmax(last_logits, dim=-1).cpu().numpy()
        if sample == 'greedy':
            next_char_idx = np.random.choice(len(probs), p=probs) 
        elif sample == 'max':
            next_char_idx = np.argmax(probs)  
        
        next_char = idx_to_char[next_char_idx]  
        generated_sequence += next_char
        input_tensor = torch.cat([input_tensor, torch.tensor([[next_char_idx]])], dim=1) 
    
    return generated_sequence

def prob_generate_context(model, context, char_to_idx, alpha_loss = 1):
    model.eval() 
    
    input_context = '#' + context[:-1]
    input_seq = [char_to_idx[char] for char in input_context] 
    input_tensor = torch.tensor(input_seq).unsqueeze(0) 
    device = model.device if hasattr(model, 'device') else next(model.parameters()).device
    input_tensor = input_tensor.to(device)
    with torch.no_grad():
        logits = model(input_tensor)  
        logits = logits.squeeze(0)  
        if alpha_loss == 1:
            probs = F.softmax(logits, dim = -1).cpu().numpy()
    result = 1 
    for i in range(len(context)):
        idx = char_to_idx[context[i]]
        result = result * probs[i,idx]
    
    return result

def dict_prob_generate_context(model, dict_prob, char_to_idx, alpha_loss = 1):
    result_dict = {}
    for context in dict_prob.keys():
        temp_prob = prob_generate_context(model, context, char_to_idx, alpha_loss)
        result_dict[context] = temp_prob
    return result_dict

def entropy_generate_context(model, N, vocab, char_to_idx, dict_prob, alpha_loss = 1):
    vocab = [item for item in vocab if item != '#']
    contexts = [''.join(c) for c in itertools.product(vocab, repeat=N)]
    sum_probs = 0
    sum_entropy = 0
    KL_divergence = 0
    for i in range(len(contexts)):
        context = contexts[i]
        temp_prob = prob_generate_context(model, context, char_to_idx, alpha_loss)
        if temp_prob != 0:
            sum_probs += temp_prob
            sum_entropy += - temp_prob*np.log(temp_prob)
            true_prob = dict_prob[context].cpu().numpy()
            if true_prob != 0:
                KL_divergence += ( true_prob * np.log(true_prob) - true_prob * np.log(temp_prob) )

    return sum_entropy, KL_divergence, sum_probs


def load_model_alphaloss(checkpoint_path):
    
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path)
    params = checkpoint['hyperparameters']
    model_name = params['model_name']
    vocab_size = params['vocab_size']
    d_model = params['d_model']
    nhead = params['nhead']
    num_layers = params['num_layers']
    hidden_dim = d_model * 4
    dropout = params['dropout']
    weight_mode, need_res, need_norm, need_FFN = params['weight_mode'], params['need_res'], params['need_norm'], params['need_FFN']

    if 'alpha_loss' in params and params['alpha_loss']!= 1:
        alpha_loss = params['alpha_loss']
    elif 'alpha_imp_loss' in params and params['alpha_imp_loss']!= 1:
        alpha_loss = params['alpha_imp_loss']
    else:
        alpha_loss = 1
    
    if model_name == 'Transformer':
        model = DecoderOnlyTransformer(
            vocab_size=vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers,
            hidden_dim=hidden_dim, dropout=dropout
        ).to(device)
    elif model_name == 'AoT':
        model = AoT(
            vocab_size=vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers,
            hidden_dim=hidden_dim, dropout=dropout, weight_mode = weight_mode, need_res=need_res,
            need_norm = need_norm, need_FFN= need_FFN
        )
    elif model_name == 'GRU':
        model = GRU(
            vocab_size=vocab_size, d_model=d_model, num_layers=num_layers,
            hidden_dim=hidden_dim, dropout=dropout
        ).to(device)
    elif model_name == 'LSTM':
        model = LSTM(
            vocab_size=vocab_size, d_model=d_model, num_layers=num_layers,
            hidden_dim=hidden_dim, dropout=dropout
        ).to(device)
    elif model_name in ['Attention_only', 'Attention_main', 'FFN_only', 'FFN_main']:
        model = Part_Transformer(
            vocab_size=vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers,
            hidden_dim=hidden_dim, dropout=dropout, mode = model_name
        ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, alpha_loss

def load_monitor_TF(checkpoint_path):
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path)
    vocab_size = len(checkpoint["vocab"])
    params = checkpoint["params"]
    d_model = params['d_model']
    nhead = params['nhead']
    num_layers = params['num_layers']
    hidden_dim = d_model * 4
    dropout = 0.1
    model = DecoderOnlyTransformer(
            vocab_size=vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers,
            hidden_dim=hidden_dim, dropout=dropout
        ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, vocab_size


def return_AoT_weight(model, N, vocab, char_to_idx):
    model.eval()  
    vocab = [item for item in vocab if item != '#']
    contexts = [''.join(c) for c in itertools.product(vocab, repeat=N)]
    num_layer = model.num_layers
    num_paths = model.nhead
    if model.need_res == True:
        num_paths += 1
    weight = torch.zeros(len(contexts), num_layer, N, num_paths)
    for i in range(len(contexts)):
        context = contexts[i]
        input_context = '#' + context[:-1]
        input_seq = [char_to_idx[char] for char in input_context] 
        input_tensor = torch.tensor(input_seq).unsqueeze(0)  # input_tensor: (1, L) where B = 1
        device = model.device if hasattr(model, 'device') else next(model.parameters()).device
        input_tensor = input_tensor.to(device)
        with torch.no_grad():
            temp_weight = model.return_weight(input_tensor)  # (layers, 1, lengths, num_path)
            temp_weight = temp_weight.squeeze()
            weight[i] = temp_weight
    weight = weight.permute(0,2,1,3)  # (num_contexts, length, num_layer, num_paths)
    return weight

def return_AoT_weight_ordered_contexts(model, contexts, N, char_to_idx):
    model.eval()
    num_layer = model.num_layers
    num_paths = model.nhead
    if model.need_res == True:
        num_paths += 1
    weight = torch.zeros(len(contexts), num_layer, N, num_paths)
    for i in range(len(contexts)):
        context = contexts[i]
        input_context = '#' + context[:-1]
        input_seq = [char_to_idx[char] for char in input_context]  
        input_tensor = torch.tensor(input_seq).unsqueeze(0)  # input_tensor: (1, L) where B = 1
        device = model.device if hasattr(model, 'device') else next(model.parameters()).device
        input_tensor = input_tensor.to(device)
        with torch.no_grad():
            temp_weight = model.return_weight(input_tensor)  # (layers, 1, lengths, num_path)
            temp_weight = temp_weight.squeeze()
            weight[i] = temp_weight
    weight = weight.permute(0,2,1,3)  # (num_contexts, length, num_layer, num_paths)
    return weight

def load_probs(context_path, model_path_list):
    dict_context = torch.load(context_path)
    dict_prob = dict_context['dict_sample']
    char_to_idx = dict_context['char_to_idx']
    dict_prob = dict(sorted(dict_prob.items(), key=lambda item: item[1], reverse=True))

    prob_list = []
    prob_list.append(np.array(list(dict_prob.values())))
    for i in range(len(model_path_list)):
        model, alpha_loss = load_model_alphaloss(model_path_list[i])
        print(alpha_loss)
        dict_generate_prob = dict_prob_generate_context(model,dict_prob,char_to_idx, alpha_loss)
        prob_list.append(np.array(list(dict_generate_prob.values())))
    return prob_list

def entropy(prob):
    return -np.sum(prob * np.log(prob), where=(prob > 0))

def return_part_entropy(prob_list, K=80):
    
    result_total, result_topK, result_rest = [], [], []
    for i in range(len(prob_list)):
        prob = prob_list[i]
        entropy_all = entropy(prob)
        entropy_topK = entropy(prob[:K])  
        entropy_rest = entropy(prob[K:])
        result_total.append(entropy_all)
        result_topK.append(entropy_topK)
        result_rest.append(entropy_rest)
        print(f"total entropy: {entropy_all:.5f}, non-sparse part: {entropy_topK:.5f}, sparse part: {entropy_rest:.5f}")
    
    return result_total, result_topK, result_rest

def return_FFN_activation(model, num_layer, contexts, char_to_idx, P):
    model.eval() 
    result_activation = torch.ones((len(contexts), num_layer, P, model.d_model*4)) #[num_contexts, num_layer, seq_length, hidden_size]
    for i in range(len(contexts)):
        context = contexts[i]
        input_context = '#' + context[:-1]
        input_seq = [char_to_idx[char] for char in input_context] 
        input_tensor = torch.tensor(input_seq).unsqueeze(0)  # input_tensor: (1, L) where B = 1
        device = model.device if hasattr(model, 'device') else next(model.parameters()).device
        input_tensor = input_tensor.to(device)
        with torch.no_grad():
            temp_activation = model.return_activation(input_tensor)  # num_layers, batch_size, seq_len, num_activation
            temp_activation = temp_activation.squeeze(1)  # num_layers, seq_len, num_activation
            threshold = 1e-6
            temp_activation = (temp_activation > threshold).float()
            result_activation[i] = temp_activation

    return result_activation   #[num_contexts, num_layer, seq_length, hidden_size]

