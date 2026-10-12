import numpy as np
import matplotlib.pyplot as plt
import torch
import random


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def plot_line(Y, l_labels, x = None, title = None, x_title = 'x', y_title = 'y', color_type = 'blue', save_path='./img.png'): 
    if color_type == 'green':
        color = ['darkseagreen', 'darkgreen', 'tan', 'darkorange', 'teal']
    elif color_type == 'blue':
        color = ['cornflowerblue', 'darkorange','olive', 'blueviolet', 'purple']
    elif color_type == 'red':
        color = ['rosybrown', 'darkorange', 'violet', 'darkmagenta', 'darkred']
    
    markers = [None, None, None, None, None]

    l_name = []
    num_lines = len(Y)
    
    plt.figure(dpi = 600, figsize=(8,6))
    
    if x == None:
        for i in range(num_lines):
            l_temp, = plt.plot(np.arange(len(Y[i]))+1, Y[i], color = color[i], linestyle = '-', linewidth = 3, marker = markers[i], ms = 4)
            l_name.append(l_temp)

    plt.legend(handles=l_name, labels=l_labels, loc='best', fontsize = 20)
    plt.grid(which='both', axis='both', linestyle = '--', linewidth = 0.5 )
    plt.tick_params(labelsize=13)

    ax=plt.gca()
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
    # ax.set_xlim([0, 100])
    # ax.set_ylim([0 ,2.0])


    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
    ax.spines['bottom'].set_linewidth(1.5);
    ax.spines['left'].set_linewidth(1.5);
    ax.tick_params(axis='both', which='both', labelsize=15, width=1.5)  

    plt.title(title,size = 22)
    plt.xlabel(x_title,size = 22)
    plt.ylabel(y_title,size = 22)
    plt.show()
    # plt.savefig(save_path)