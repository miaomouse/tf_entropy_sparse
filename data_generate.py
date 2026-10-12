import random
import itertools
import torch
import torch.nn.functional as F
import torch.utils.data as data
from collections import Counter
import numpy as np

def generate_N_transition(vocab, N, add, dist = 'self'):
    A = len(vocab)
    contexts = [''.join(c) for c in itertools.product(vocab, repeat=N)]
    
    if dist == 'self':
        transitions = torch.zeros((len(contexts), A))
        for i in range(len(contexts)):
            indices = torch.randperm(A)[:2] 
            transitions[i, indices[0]] = 0.8  
            transitions[i, indices[1]] = 0.2   
        # for i in range(len(contexts)):
        #     indices = torch.randperm(A)[:3]  
        #     transitions[i, indices[0]] = 0.6 
        #     transitions[i, indices[1]] = 0.3  
        #     transitions[i, indices[2]] = 0.1  
        # for i in range(len(contexts)):
        #     indices = torch.randperm(A)[:2]  
        #     transitions[i, indices[0]] = 0.9  
        #     transitions[i, indices[1]] = 0.1
            
    context_to_idx = {context: i+add for i, context in enumerate(contexts)}
    return context_to_idx, transitions

def generate_1toP_transition(vocab, P):
    context_to_idx = {}
    transitions = None
    add = 0
    for i in range(1,P+1):
        temp_idx, temp_trans = generate_N_transition(vocab, i, add)
        context_to_idx = {**context_to_idx, **temp_idx}
        if transitions == None:
            transitions = temp_trans
        else:
            transitions = torch.cat((transitions, temp_trans), dim = 0)
        add = transitions.shape[0]

    begin_trans = torch.rand((1, len(vocab)))
    begin_trans = F.softmax(begin_trans, dim=1)
    transitions = torch.cat((transitions, begin_trans), dim = 0)
    add_dict = {'#': add}
    context_to_idx = {**context_to_idx, **add_dict}
    
    return context_to_idx, transitions, add+1


def prob_context(context, context_to_idx, transitions, P, char_to_idx): 
    
    idx = context_to_idx['#']
    temp_probs = transitions[idx]
    prob = temp_probs[char_to_idx[context[0]]]
    result = prob
    
    for i in range(1, len(context)):
        idx = context_to_idx[context[max(0, i-P):i]]
        temp_probs = transitions[idx]
        prob = temp_probs[char_to_idx[context[i]]]
        result = result * prob
    return result 
    
def entropy_context(vocab, N, context_to_idx, transitions, P, char_to_idx):
    vocab = [item for item in vocab if item != '#']
    contexts = [''.join(c) for c in itertools.product(vocab, repeat=N)]
    print(len(contexts))
    sum_probs = 0
    sum_entropy = 0
    dict_prob = {}
    for i in range(len(contexts)):
        context = contexts[i]
        temp_prob = prob_context(context, context_to_idx, transitions, P, char_to_idx)
        dict_prob[context] = temp_prob
        if temp_prob != 0:
            sum_probs += temp_prob
            sum_entropy += - temp_prob*torch.log(temp_prob)
    return sum_entropy, sum_probs, dict_prob


def generate_string(L, vocab, context_to_idx, transitions, P):
    result = ''
    idx = context_to_idx['#']
    probs = transitions[idx]
    next_char = random.choices(vocab, weights=probs.tolist())[0]
    result += next_char
       
    for _ in range(2,L+1):
        if len(result) <= P:
            idx = context_to_idx[result]
            probs = transitions[idx]
            next_char = random.choices(vocab, weights=probs.tolist())[0]
            result += next_char
        else:
            context = ''.join(result[-P:])
            idx = context_to_idx[context]
            probs = transitions[idx]
            next_char = random.choices(vocab, weights=probs.tolist())[0]
            result += next_char
    
    return '#' + result


class StringDataset(data.Dataset):
    def __init__(self, strings, char_to_idx):
        self.strings = strings
        self.char_to_idx = char_to_idx
    
    def __len__(self):
        return len(self.strings)
    
    def __getitem__(self, idx):
        s = self.strings[idx]
        input_seq = [self.char_to_idx[c] for c in s[:-1]]  
        target_seq = [self.char_to_idx[c] for c in s[1:]]  
        input_tensor = torch.tensor(input_seq)
        target_tensor = torch.tensor(target_seq)
        
        return input_tensor, target_tensor

def strings_true_entropy(strings, dict_prob):
    strings = [string[1:] for string in strings]
    sampled_counts = Counter(strings)
    total_samples = len(strings)
    dict_sample = {s: count / total_samples for s, count in sampled_counts.items()}
    entropy_sample = -sum(p * np.log(p) for p in dict_sample.values())
    for s in dict_prob:
        if s not in dict_sample:
            dict_sample[s] = 0

    sample_true_KL = 0.0
    for s in dict_prob:
        p_true = dict_prob[s]
        if p_true > 0:
            p_sample = dict_sample.get(s, 0)
            if p_sample == 0:
                print(f"String '{s}' has true probability {p_true} but was not sampled.")
                p_sample = 1e-10 
            
            sample_true_KL += p_true * (np.log(p_true) - np.log(p_sample))
    
    dict_sample = {k: torch.tensor(v) for k, v in dict_sample.items()}

    return entropy_sample, sample_true_KL, dict_sample

