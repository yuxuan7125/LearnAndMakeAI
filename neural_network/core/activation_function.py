import numpy as np


def forward(act_fc: str, Y: np.ndarray) -> np.ndarray:
    if act_fc == "ReLU":
        return np.maximum(0, Y)
    elif act_fc == "reverse_ReLU":
        return np.minimum(0, Y)
    else:
        return Y

def backward(act_fc: str, d: np.ndarray, history: np.ndarray) -> np.ndarray:
    if act_fc == "ReLU":
        return d * (history[-1] > 0)
    elif act_fc == "reverse_ReLU":
        return d * (history[-1] < 0)
    else:
        return d