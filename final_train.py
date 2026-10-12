import torch
import torch.utils.data as data
import torch.nn as nn
from utils import setup_seed
from data_generate import StringDataset, entropy_context, generate_1toP_transition, generate_string, strings_true_entropy
from models import DecoderOnlyTransformer, GRU, LSTM, Part_Transformer, AoT
from train import train_final_model
from itertools import product

seed = 43
cuda = ":2"

device = torch.device("cuda"+cuda  if torch.cuda.is_available() else "cpu")
setup_seed(seed)

def selected_model_train(seed, device, save_dir_path):
    device = torch.device("cuda"+cuda if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    setup_seed(seed)

    dropout = 0.1
    batch_size = 512
    lr = 0.001
    epochs = 1
    
    def build_model_configs(model_names, dims, nheads, num_layers):
        params_config = [
            {'model_name': model_name, 'd_model': d, 'nhead': nhead, 'num_layers': num_layers}
            for model_name, d, nhead, num_layers in product(model_names, dims, nheads, num_layers)
        ]
        # print(params_config)
        return params_config
    
    
    # params_tf_base = build_model_configs(model_names=["Transformer"], dims = [8, 16, 32, 64], nheads = [4],num_layers= [5, 8])   
    # params_rnn_base = build_model_configs(model_names=["GRU", "LSTM"], dims = [8, 16, 32, 64], nheads = [0], num_layers= [1])
    # params_rnn_add = build_model_configs(model_names=["GRU", "LSTM"], dims = [12,20,24,28], nheads = [0], num_layers= [1])
    # params_tf_ablation = build_model_configs(model_names=["Transformer"], dims = [8, 16, 32, 64], nheads = [4],num_layers= [3, 4, 6])
    # params_ffn_ablation = build_model_configs(model_names=["Attention_only", "Attention_main", "FFN_main"], dims = [8, 16, 32, 64], nheads = [4],num_layers= [3,4,5,6,8])

    # d_models       = [8, 16, 32, 64]
    # weight_modes   = [None, 'dynamic']
    # num_layers     = [5, 8]
    
    # params_aot = [{'model_name': 'AoT','d_model': d, 'weight_mode': w, 'num_layers': nl,
    #         'nhead': 4, 'need_res': True, 'need_norm': True,'need_FFN': True}
    #     for d, w, nl in product(d_models, weight_modes, num_layers)
    # ]
    
    # params_test = build_model_configs(model_names=["Transformer"], dims = [4], nheads = [2],num_layers= [5])
    # params_combination =  params_test + params_tf_base + params_rnn_base + params_rnn_add + \
    #                     params_tf_ablation + params_ffn_ablation + params_aot
    
    
    # here is a test example, you can run all configurations above
    params_combination = [{'model_name': "Transformer", 'd_model': 64, 'nhead': 4, 'num_layers': 5}]
    
    print('The number of models needed to train: ', len(params_combination))

    for i in range(len(params_combination)):
        params = params_combination[i]
        model_name = params['model_name']
        d_model = params['d_model']
        nhead = params['nhead']
        num_layers = params['num_layers']
        hidden_dim = d_model * 4
        alpha_loss = 1 
        alpha_imp_loss = 1

        weight_mode, need_res, need_norm, need_FFN, forward_mode, need_key = None, None, None, None, None, None
        if model_name == 'AoT':
            weight_mode, need_res, need_norm, need_FFN = params['weight_mode'], params['need_res'], params['need_norm'], params['need_FFN']
        dataset = StringDataset(strings, char_to_idx) 
        dataloader = data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        if model_name == 'Transformer':
            model = DecoderOnlyTransformer(
                vocab_size=len(vocab), d_model=d_model, nhead=nhead, num_layers=num_layers,
                hidden_dim=hidden_dim, dropout=dropout
            ).to(device)
        elif model_name == 'AoT':
            model = AoT(
                vocab_size=len(vocab), d_model=d_model, nhead=nhead, num_layers=num_layers,
                hidden_dim=hidden_dim, dropout=dropout, weight_mode = weight_mode, need_res=need_res,
                need_norm = need_norm, need_FFN= need_FFN
            ).to(device)
        elif model_name == 'GRU':
            model = GRU(
                vocab_size=len(vocab), d_model=d_model, num_layers=num_layers,
                hidden_dim=hidden_dim, dropout=dropout
            ).to(device)
        elif model_name == 'LSTM':
            model = LSTM(
                vocab_size=len(vocab), d_model=d_model, num_layers=num_layers,
                hidden_dim=hidden_dim, dropout=dropout
            ).to(device)
        elif model_name in ['Attention_only', 'Attention_main', 'FFN_only', 'FFN_main']:
            model = Part_Transformer(
                vocab_size=len(vocab), d_model=d_model, nhead=nhead, num_layers=num_layers,
                hidden_dim=hidden_dim, dropout=dropout, mode = model_name
            ).to(device)
        else:
            raise ValueError(f"Unsupported model name '{model_name}'. Please choose a correct model name.")
        
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        criterion = nn.CrossEntropyLoss().to(device) 
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
        save_every_step = len(dataloader)
        save_name = "{model_name}_{d_model}_{nhead}_{num_layers}_".format(model_name = model_name, d_model = d_model, nhead = nhead, num_layers = num_layers)
       
        if model_name == 'AoT':
            save_name = save_name + "{weight_mode}_{need_res}_{need_norm}_{need_FFN}_".format(weight_mode = weight_mode, need_res = need_res, need_norm = need_norm, need_FFN = need_FFN)
        save_path = save_dir_path + save_name
        json_log_path= save_path + "training_log.json"
        print(save_path)

        hyperparameters = {
            'vocab_size': len(vocab), 'd_model': d_model, 'nhead': nhead, 'num_layers': num_layers, 'hidden_dim': hidden_dim, 'dropout': dropout,
            'batch_size': batch_size, 'lr': lr, 'epochs': epochs, 'alpha_loss': alpha_loss, 'alpha_imp_loss': alpha_imp_loss,
            'save_every_step': save_every_step, 'save_path':save_path, 'json_log_path':json_log_path,
            'L': L, 'P':P, 'vocab': vocab, 'char_to_idx': char_to_idx, 'dict_prob':dict_prob, 'dict_sample': dict_sample,
            'model_name': model_name,
            'weight_mode': weight_mode, 'need_res': need_res, 'need_norm': need_norm, 'need_FFN': need_FFN
            }

        entropy, token_loss, token_list, entropy_list, KL_list = train_final_model(model, dataloader, criterion, optimizer, hyperparameters, seed, device, save = True)
        torch.save({'token_loss': token_loss, 'token_list': token_list, 'entropy_list': entropy_list, 'KL_list': KL_list}, save_path + "final_result.pt")

seed = 43
cuda = ":2"
save_dir_path = 'result_82_L5/'

device = torch.device("cuda"+cuda  if torch.cuda.is_available() else "cpu")
setup_seed(seed)

A = 5  # Vocabulary size
L = 5  #  input_seq: '# + char*(L-1)',  target_seq: 'char*L'
P = 5  # the order of conditional probablity
num_strings = 65536

vocab = [chr(ord('a') + i) for i in range(A)]
result = sum(A**i for i in range(P+1))
context_to_idx, transitions, total = generate_1toP_transition(vocab, P)
string = generate_string(L, vocab, context_to_idx, transitions, P)

print("Vocabulary:", vocab, "the number of idx:", result)
print('the generated string:', string, 'Length:', len(string))

strings = [generate_string(L, vocab, context_to_idx, transitions,P) for _ in range(num_strings)]
vocab = vocab + ['#']
char_to_idx = {char: idx for idx, char in enumerate(vocab)}
idx_to_char = {idx: char for char, idx in char_to_idx.items()}
sum_entropy, sum_probs, dict_prob = entropy_context(vocab, P, context_to_idx, transitions, P, char_to_idx)
print('the theoretical entropy of target distribution is ', sum_entropy.numpy())

true_entropy, true_sample_KL,  dict_sample= strings_true_entropy(strings, dict_prob)

print('the entropy of the sampled distirbution is ', true_entropy)
print('The KL between the sampled distribution and the ideal target distribution', true_sample_KL.numpy())

torch.save({'dict_prob':dict_prob, 'vocab':vocab, 'char_to_idx': char_to_idx, 'P': P,
            'strings': strings, 'dict_sample': dict_sample,
            'true_entropy': true_entropy, 'tgt_entropy': sum_entropy,
            }, save_dir_path + 'dict_prob.pth')
selected_model_train(seed, device, save_dir_path)