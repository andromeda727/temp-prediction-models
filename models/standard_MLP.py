import torch
import numpy as np
import torch.nn as nn
import einops
# Author: James Connolly

class StandardMLP(nn.Module):
    '''Creates a simple MLP module using two linear layers with one hidden layer (in_dim-->h_dim-->ReLU-->out_dim)'''
    def __init__(self, in_dim, h_dim, out_dim):
        super(StandardMLP, self).__init__()
        self.linear = nn.Linear(in_dim, h_dim)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(h_dim, out_dim)

    def forward(self, X):
        '''Assumes X is in (batch, in_vector) format [e.g. input is pre-flattened if necessary]'''
        out = self.linear(X) # dim = (batch, h_dim) -- h_dim = 16 in our implementation
        out = self.activation(out) # dim = (batch, h_dim)
        out = self.linear2(out) # dim = (batch, out_dim) -- out_dim = 2 in our implementation
        return einops.rearrange(out, 'b f -> b 1 f') # dim = (batch, 1, out_dim)

