import numpy as np
import torch

def data_loading(x, batch_size, context_length, device):
    starting_indices = np.random.randint(len(x)-context_length, size=batch_size)
    first = starting_indices[:, None] + np.arange(context_length)
    second = first + 1
    first_tensor = torch.tensor(x[first], dtype=torch.long, device=device)
    second_tensor = torch.tensor(x[second], dtype=torch.long, device=device)
    return (first_tensor, second_tensor)