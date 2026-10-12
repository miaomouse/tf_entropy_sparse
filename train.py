import torch
import os
import json
from utils import setup_seed
from inference import entropy_generate_context
from models import DecoderOnlyTransformer

def save_training_checkpoint(checkpoint_path, loss, entropy,
                              model_state_dict, optimizer_state_dict,  
                              epoch, batch_idx, total_tokens, hyperparameters):
    torch.save({
        'epoch': 0,
        'batch_idx': 0,
        'total_tokens': 0,
        'model_state_dict': model_state_dict,
        'optimizer_state_dict': optimizer_state_dict,
        'loss': loss,
        'entropy': entropy,
        'hyperparameters': hyperparameters
    }, checkpoint_path)
    print(f"checkpoint saved at {checkpoint_path}")


def save_training_information(json_log_path, total_tokens, loss, entropy, KL):
    with open(json_log_path, 'a') as f:  
        log_entry = {"total_tokens": total_tokens, "loss": loss, "entropy": entropy, "KL": KL}
        json.dump(log_entry, f)
        f.write("\n") 

def train_final_model(model, dataloader, criterion, optimizer, hyperparameters, seed, device, save = True):
    setup_seed(seed)
    epochs = hyperparameters['epochs']
    save_path = hyperparameters['save_path']
    json_log_path = hyperparameters['json_log_path']
    P = hyperparameters['P']
    vocab = hyperparameters['vocab']
    char_to_idx = hyperparameters['char_to_idx']
    # dict_prob = hyperparameters['dict_prob']
    dict_prob = hyperparameters['dict_sample']
    alpha_loss = hyperparameters['alpha_loss']
    alpha_imp_loss = hyperparameters['alpha_imp_loss']

    if alpha_loss!= 1:
        alpha_pred = alpha_loss
    elif alpha_imp_loss != 1:
        alpha_pred = alpha_imp_loss
    else:
        alpha_pred = 1

    if not os.path.exists(json_log_path):
        with open(json_log_path, 'w') as f:
            pass  
    elif os.path.getsize(json_log_path) > 0:
        with open(json_log_path, 'w') as f:
            pass 

    token_loss = []
    token_list = []
    entropy_list = []
    KL_list = []
    total_tokens = 0   

    epoch = 0
    epoch_loss = 0
    for batch_idx, (input_seq, target_seq) in enumerate(dataloader):
        optimizer.zero_grad()
        input_seq = input_seq.to(device)  # input_seq: (B, L), dtype = torch.int64
        target_seq = target_seq.to(device)  # target_seq: (B, L), dtype = torch.int64
        logits = model(input_seq)  # logits: (B, L, A), dtype = torch.float32
        loss = criterion(logits.view(-1, logits.shape[-1]), target_seq.view(-1))  # (B,L,A)->(B*L,A), (B,L)->(B*L)
        epoch_loss += loss.item()
    entropy, KL, *_ = entropy_generate_context(model, P, vocab, char_to_idx, dict_prob, alpha_pred)
    epoch_loss = epoch_loss / len(dataloader)
    
    token_list.append(total_tokens)
    token_loss.append(loss.item())
    entropy_list.append(entropy)
    KL_list.append(KL)
    print(f"Epoch {epoch}/{epochs}, Loss: {epoch_loss}, Entropy: {entropy}, KL: {KL}")
    save_training_information(json_log_path, total_tokens, epoch_loss, entropy, KL)
    
    for epoch in range(epochs):
        model.train()  
        epoch_loss = 0
        entropy = 0
        for batch_idx, (input_seq, target_seq) in enumerate(dataloader):
            optimizer.zero_grad()
            
            input_seq = input_seq.to(device)  # input_seq: (B, L), dtype = torch.int64
            target_seq = target_seq.to(device)  # target_seq: (B, L), dtype = torch.int64
            logits = model(input_seq)  # logits: (B, L, A), dtype = torch.float32
            loss = criterion(logits.view(-1, logits.shape[-1]), target_seq.view(-1))  # (B,L,A)->(B*L,A), (B,L)->(B*L)
            loss.backward()
            optimizer.step()
            record_loss = loss

            batch_tokens = input_seq.numel()  # batch_size * seq_len
            total_tokens += batch_tokens  
            epoch_loss += record_loss.item()
            
        epoch_loss = epoch_loss / len(dataloader)
        entropy, KL, *_ = entropy_generate_context(model, P, vocab, char_to_idx, dict_prob, alpha_pred)
        token_list.append(total_tokens)
        token_loss.append(epoch_loss)  
        entropy_list.append(entropy)
        KL_list.append(KL)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss}, Entropy: {entropy}, KL: {KL}")
        save_training_information(json_log_path, total_tokens, epoch_loss, entropy, KL)

    if save == True:
        checkpoint_path = save_path + "final_checkpoint.pt"
        save_training_checkpoint(checkpoint_path, epoch_loss, entropy,
                                      model.state_dict(), optimizer.state_dict(),  
                                      epoch, batch_idx, total_tokens, hyperparameters)
    
    return entropy, token_loss, token_list, entropy_list, KL_list 


def load_checkpoint(checkpoint_path):
    
    checkpoint = torch.load(checkpoint_path)
    
 
    epoch = checkpoint['epoch']
    batch_idx = checkpoint['batch_idx']
    total_tokens = checkpoint['total_tokens']
    loss = checkpoint['loss']
    hyperparameters = checkpoint['hyperparameters']
    
    vocab_size = hyperparameters['vocab_size']
    d_model = hyperparameters['d_model']
    nhead = hyperparameters['nhead']
    num_layers = hyperparameters['num_layers']
    hidden_dim = hyperparameters['hidden_dim']
    dropout = hyperparameters['dropout']

    model = DecoderOnlyTransformer(
        vocab_size= vocab_size, d_model=d_model, nhead=nhead, num_layers=num_layers,
        hidden_dim=hidden_dim, dropout=dropout
    )
    optimizer = torch.optim.Adam(model.parameters())

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict']) 
     
     
    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"Resuming training from epoch {epoch}, batch {batch_idx}, total tokens {total_tokens}")
    
    return model, optimizer, hyperparameters, epoch, batch_idx, total_tokens, loss

