import numpy as np
from .data import load_train_result

def get_loss(data: np.ndarray, filepath: str = "neural_network/train_result/model_weights.pkl") -> float:
    result = load_train_result(filepath)
    W, B, act_fc, inputs_scale = result.values()

    inputs = data[:, :-1].copy()
    inputs /= inputs_scale
    outputs = data[:, -1].reshape(-1,1)

    Y = inputs
    for i in range(len(W)):
        Y = Y @ W[i] +B[i]
        if act_fc[i] == "ReLU":
            Y = np.maximum(0, Y)
        if act_fc[i] == "reverse_ReLU":
            Y = np.minimum(0, Y)

    error = Y - outputs
    loss = np.mean(error**2)

    return loss
