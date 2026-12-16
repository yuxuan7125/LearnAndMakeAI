import numpy as np


def forward(act_fc: str, Y: np.ndarray) -> np.ndarray:
    if act_fc == "ReLU":
        return np.maximum(0, Y)
    elif act_fc == "Leaky_ReLU":
            return np.maximum(0.01*Y, Y)
    elif act_fc == "reverse_ReLU":
        return np.minimum(0, Y)
    elif act_fc == "Sigmoid":
        return 1 / (1 + np.exp(-Y))
    elif act_fc == "Tanh":
        return np.tanh(Y)
    elif act_fc == "ELU":
        return np.where(Y > 0, Y, np.exp(Y) - 1)
    else:
        return Y

def backward(act_fc: str, d: np.ndarray, history: np.ndarray) -> np.ndarray:
    if act_fc == "ReLU":
        return d * (history > 0)
    elif act_fc == "Leaky_ReLU":
            return d * np.where(history > 0, 1, 0.01)
    elif act_fc == "reverse_ReLU":
            return d * (history < 0)
    elif act_fc == "Sigmoid":
        return d * history * (1 - history)
    elif act_fc == "Tanh":
        return d * (1 - np.tanh(history) ** 2)
    elif act_fc == "ELU":
        return d * np.where(history > 0, 1, np.exp(history)    )
    else:
        return d