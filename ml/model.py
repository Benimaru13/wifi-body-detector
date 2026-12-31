import torch
import torch.nn as nn


def network():
    return nn.Sequential(
        # first Conv layer
        nn.Conv1d(104, 16, kernel_size=7, stride=2), 
        nn.ReLU(),
        # second conv layer
        nn.Conv1d(16, 32, kernel_size=5, stride=2), 
        nn.ReLU(),
        # third conv layer
        nn.Conv1d(32, 32, kernel_size=7),
        nn.ReLU(),
        # summarize features if not within fixed time windows. else don't. nn.AdaptiveAvgPool1d(4), 
        nn.AdaptiveAvgPool1d(4),
        # Flatten it to reduce it to just (Batch, Channels)
        nn.Flatten(),
        # map the feature values to their appropriate predicted values (Csi data - (x,y,z) coordinates)
        nn.Linear(128, 99), # I am not sure what he dimensions of the in_features are for the linear layer so lets keep it ambigous for now wiht Lazy Linear
    )