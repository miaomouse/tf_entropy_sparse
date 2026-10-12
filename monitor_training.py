import torch
import os
import json
from utils import setup_seed
from inference import entropy_generate_context, return_FFN_activation
from data_generate import StringDataset
import torch.utils.data as data
import torch.nn as nn
from models import DecoderOnlyTransformer
import numpy as np

def monitor_FFN_avtivation(base_path, params, save_dir_path, mode, seed, device):
    context_path = base_path + 'dict_prob.pth'
    print("Using device:", device)
    setup_seed(seed)

    dropout, batch_size, lr, epochs = 0.1, 512, 0.001, 100
    num_bins = 10

    dict_context = torch.load(context_path)
    vocab = dict_context["vocab"]
    dict_prob = dict_context['dict_prob'] 
    char_to_idx = dict_context['char_to_idx']
    P = dict_context['P']
    dict_prob = dict(sorted(dict_prob.items(), key=lambda item: item[1], reverse=True))
    contexts = list(dict_prob.keys())  
    
    print("the model to train is ", params, mode)
    model_name, d_model, nhead, num_layers = params["model_name"], params["d_model"], params["nhead"], params["num_layers"]
    hidden_dim = d_model * 4
    model = DecoderOnlyTransformer(vocab_size=len(vocab), d_model = d_model, nhead=nhead,  
                                   num_layers=num_layers, hidden_dim = hidden_dim, dropout=dropout).to(device)
    
    strings = dict_context["strings"]
    dataset = StringDataset(strings, char_to_idx)  
    dataloader = data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss().to(device)
    if mode == "Adam":
        optimizer, prefix = torch.optim.Adam(model.parameters(), lr=lr), "Adam_"
    elif mode == "AdamW":
        optimizer, prefix = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2), "AdamW_"
    elif mode == "SGD":
        optimizer, prefix = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9), "SGD_"
    elif mode == "RMSprop":
        optimizer, prefix = torch.optim.RMSprop(model.parameters(), lr=lr*0.5, alpha=0.999, eps=1e-8, weight_decay=1e-2, momentum=0.9), "*0.5_RMSprop_"
    elif mode == "Adam_2nd":
        optimizer, prefix = torch.optim.Adam(model.parameters(), lr=lr*0.5, betas=(0.01, 0.999)), "*0.5_Adam_2nd_"
    elif mode == "Adam_1nd":
        optimizer, prefix = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.01)), "Adam_1nd_"
    else:
        raise ValueError(f"Unknown optimizer mode: {mode}")

    
    token_loss, token_list, entropy_list, KL_list, activation_list = [], [], [], [], []
    total_tokens = 0 

    for i in range(epochs + 1):
        model.train()  
        epoch, epoch_loss, entropy = i, 0, 0
        for batch_idx, (input_seq, target_seq) in enumerate(dataloader):
            optimizer.zero_grad()
            input_seq = input_seq.to(device)  # input_seq: (B, L), dtype = torch.int64
            target_seq = target_seq.to(device)  # target_seq: (B, L), dtype = torch.int64
            logits = model(input_seq)  # logits: (B, L, A), dtype = torch.float32
            loss = criterion(logits.view(-1, logits.shape[-1]), target_seq.view(-1))  # (B,L,A)->(B*L,A), (B,L)->(B*L)
            if epoch > 0:
                loss.backward()
                optimizer.step()
            record_loss = loss
            batch_tokens = input_seq.numel()  # batch_size * seq_len
            total_tokens += batch_tokens  
            epoch_loss += record_loss.item()
        
        epoch_loss = epoch_loss / len(dataloader)
        entropy, KL, *_ = entropy_generate_context(model, P, vocab, char_to_idx, dict_prob)
        temp_activation = return_FFN_activation(model, num_layers, contexts, char_to_idx, P)  # torch: [num_contexts, num_layer, seq_length, hidden_size]
        proportions, bin_edges = return_proportions(temp_activation, d_model, num_layers, contexts, P, num_bins)  # np: [num_bins + 1]
        token_list.append(total_tokens)
        token_loss.append(epoch_loss)  
        entropy_list.append(entropy)
        KL_list.append(KL)
        activation_list.append(proportions)
        print(f"Epoch {epoch}/{epochs}, Loss: {epoch_loss}, Entropy: {entropy}, KL: {KL}")
        
    
    save_name = prefix + "{model_name}_{d_model}_{nhead}_{num_layers}_".format(model_name = model_name, d_model = d_model, nhead = nhead, num_layers = num_layers)
    save_path = save_dir_path + save_name + "final_checkpoint.pt"
    torch.save({
    'params': params, 
    'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
    'token_loss': token_loss, 'token_list': token_list, 'entropy_list': entropy_list, 'KL_list': KL_list, 'activation_list': activation_list, 'bin_edges': bin_edges, 'num_bins': num_bins, 
    'dict_context': dict_context, 'P':P, 'vocab': vocab, 'char_to_idx': char_to_idx, 'dict_prob':dict_prob, 'strings': strings, 'contexts': contexts
    }, save_path)
    print(f"result save at {save_path}")

def compute_activation_distribution(activations, num_bins=10, max_value = 1):
    
    zero_count = np.sum(activations == 0)
    zero_ratio = zero_count / activations.shape[0]
    activations_nonzero = activations[activations > 0]
    bin_edges = np.linspace(1e-10, max_value, num_bins + 1)  
    counts, _ = np.histogram(activations_nonzero, bins=bin_edges)
    proportions_nonzero = counts / activations.shape[0]
    proportions = np.concatenate(([zero_ratio], proportions_nonzero))
    bin_edges = np.linspace(0, max_value, num_bins + 1)  
    return proportions, bin_edges

def return_proportions(temp_result, d_model, num_layer, contexts, P, num_bins = 10):
    temp_result = temp_result.permute(1,3,0,2)  #[num_layer, hidden_size,  num_contexts, seq_length]
    temp_result = temp_result.reshape(num_layer*d_model*4, len(contexts)*P)  
    num_case = len(contexts) * P  
    temp_result = temp_result.sum(dim = 1)  
    temp_result = temp_result.numpy()
    proportions, bin_edges = compute_activation_distribution(temp_result, num_bins, max_value=num_case)
    return proportions, bin_edges

seed = 43
cuda = ":2"
device = torch.device("cuda"+cuda if torch.cuda.is_available() else "cpu")
setup_seed(seed)

params = {'model_name': 'Transformer', 'd_model': 64, 'nhead': 4, 'num_layers': 8} 
base_paths = [
    ("./result_82_L5/", "./monitor_result/result_82_L5/"),
]
modes = ["Adam", "SGD", "RMSprop", "Adam_2nd", "AdamW"]
for base_path, save_dir_path in base_paths:
    for mode in modes:
        monitor_FFN_avtivation(base_path, params, save_dir_path, mode=mode, seed=seed, device=device)
