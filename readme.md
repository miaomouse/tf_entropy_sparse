### Basic train setting

To train the model mentioned in the paper, you can run "**python final_train.py**".

In **final_train.py**, you can select the model configurations you wanted in function **selected_model_train()**, between line 35 and line 52.

The basic model names include "Transformer", "GRU", "LSTM", "Attention-only", "Attention-main", "FFN-main".

The result will be saved at directory "result_82_L5" by default, including Loss, Entropy and KL divergence.

You can also modify the target distribution in **data_generate.py**.

### Modified Attention (by introduing the routing mechanism bewteen heads and residual connection)

If you want to run the modified attention module in Section 4.1, the model name should be "AoT".

After training, the weight of all paths can be get by the method **return_weight()** of model AoT.
 
### Monitor FFN activation 

You can monitor the activation of neurons in FFN by running "**python monitor_training.py**", and the result will be save at "monitor_result/result_82_L5/" by default.

You can get the proportion of activated neurons in each bin in the saved vairable **activation_list**.