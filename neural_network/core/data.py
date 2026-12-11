import os
import numpy as np
import pickle


def check_train_result(filepath: str = "neural_network/train_result/model_weights.pkl") -> bool:
    return os.path.exists(filepath)

def save_train_result(W: list, B: list, act_fc: list, inputs_scale: np.ndarray, filepath: str = "neural_network/train_result/model_weights.pkl") -> None:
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


def load_train_result(filepath: str = "neural_network/train_result/model_weights.pkl", *, force: bool=False) -> dict:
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


def save_result_to_md(filepath: str, num: int, times: int, train_loss: float, test_loss: float) -> None:
    folder = os.path.dirname(filepath)
    if folder:
        os.makedirs(folder, exist_ok=True)

    content = ""
    action = "a"
    if num == 1:
        action = "w"
        content = "| 訓練編號 | 訓練次數 | train_loss | test_loss |\n"
        content += "|:---:"*4 + "|\n"
        content += f"|{num}|{times}|{train_loss}|{test_loss}|\n"
    elif num == -1:
        content += "| | | | |\n"
        content += f"|average|{times}|{train_loss}|{test_loss}|\n"
    else:
        content += f"|{num}|{times}|{train_loss}|{test_loss}|\n"

    with open(filepath, action, encoding="utf-8") as file:
        file.write(content)
