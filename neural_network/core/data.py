import os
import numpy as np
import pickle


def check_train_result(filepath: str = "neural_network/train_result/model_weights.npz") -> bool:
    return os.path.exists(filepath)

def save_train_result(W: list, B: list, act_fc: list, inputs_scale: np.ndarray, filepath: str = "neural_network/train_result/model_weights.npz") -> None:
    folder = os.path.dirname(filepath)
    if folder:
        os.makedirs(folder, exist_ok=True)

    result = {
        "W" : W,
        "B" : B,
        "act_fc" : act_fc,
        "inputs_scale" : inputs_scale
    }
    with open(filepath, "wb") as file:
        pickle.dump(result, file)
    print(f"\ntrain result save at {filepath}\n")


def load_train_result(filepath: str = "neural_network/train_result/model_weights.npz", *, force: bool=False) -> dict:
    if not os.path.exists(filepath):
        if not force:
            print("\nno file\n")
            return {"W" : [],
                    "B" : [],
                    "act_fc" : [],
                    "inputs_scale" : np.array([])}
        else:
            raise FileNotFoundError()
    
    with open(filepath, "rb") as data:
        return pickle.load(data)
