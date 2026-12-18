import numpy as np


def forward(act_fc: str, Y: np.ndarray) -> np.ndarray:
    if act_fc == "ReLU":
        return np.maximum(0, Y)
    if act_fc == "reverse_ReLU":
        return np.minimum(0, Y)
    elif act_fc == "Leaky_ReLU":
        return np.maximum(0.01 * Y, Y)
    elif act_fc == "reverse_Leaky_ReLU":
        return np.minimum(-0.01 * Y, Y)
    elif act_fc == "sin":
        return np.sin(Y)
    elif act_fc == "reciprocal":
        return np.where(Y == 0, 0, (1 / np.where(Y > 0, Y+1, Y-1)))
    elif act_fc.startswith("power_"):
        power = float(act_fc.removeprefix("power_"))
        return Y ** power
    elif act_fc == "abs":
        return np.abs(Y)
    else:
        return Y

def backward(act_fc: str, d: np.ndarray, history: np.ndarray) -> np.ndarray:
    if act_fc == "ReLU":
        return d * (history > 0)
    if act_fc == "reverse_ReLU":
        return d * (history < 0)
    elif act_fc == "Leaky_ReLU":
        return d * np.where(history > 0, 1, 0.01)
    elif act_fc == "reverse_Leaky_ReLU":
        return d * np.where(history < 0, 1, -0.01)
    elif act_fc == "sin":
        return d * np.cos(history)
    elif act_fc == "reciprocal":
        return d * np.where(history > 0, -1/(history+1)**2, (np.where(history < 0, -1/(history-1)**2, 0)))
    elif act_fc.startswith("power_"):
        power = float(act_fc.removeprefix("power_"))
        return d * power * history ** (power-1)
    elif act_fc == "abs":
        return d * np.where(history > 0, 1, (np.where(history < 0, -1, 0)))
    else:
        return d