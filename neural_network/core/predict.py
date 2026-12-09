import numpy as np
from .data import load_train_result


def predict(filepath: str = "neural_network/train_result/model_weights.npz") -> None:
    result = load_train_result(filepath)
    W, B, act_fc, inputs_scale = result.values()
    
    # predict
    test_input = [0, 0]
    test_input[0] = int(input("x1 = "))
    test_input[1] = int(input("x2 = "))
    test_input = np.array(test_input, dtype=float).reshape(-1,2)
    test_input /= inputs_scale
    Y = test_input
    for i in range(len(W)):
        Y = Y @ W[i] +B[i]
        if act_fc[i] == "ReLU":
            Y = np.maximum(0, Y)
    print(f"Y = {Y}")