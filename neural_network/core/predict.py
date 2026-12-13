import numpy as np
from .data import load_train_result
from .activation_function import forward


def predict(filepath: str = "neural_network/train_result/model_weights.pkl") -> None:
    result = load_train_result(filepath)
    W, B, act_fc, inputs_scale = result.values()
    num_inputs = len(inputs_scale)
    
    # predict
    test_input = [0.0] * num_inputs
    for i in range(num_inputs):
        test_input[i] = int(input(f"x{i+1} = "))
    test_input = np.array(test_input, dtype=float).reshape(-1,num_inputs)
    test_input /= inputs_scale
    Y = test_input
    for i in range(len(W)):
        Y = Y @ W[i] +B[i]
        Y = forward(act_fc[i], Y)
    print(f"Y = {Y}")