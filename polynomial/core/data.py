import os
import numpy as np

def check_train_result(filepath: str = "polynomial/train_result/model_weights.npz") -> bool:
    return os.path.exists(filepath)

def save_train_result(parms: np.ndarray, scale_factor: np.ndarray, degree: list, filepath: str = "polynomial/train_result/model_weights.npz") -> None:
    num_inputs = len(scale_factor)
    for i in range(num_inputs):
        for j,dg in enumerate(degree):
            parms[i * len(degree) + j] /= (scale_factor[i] ** dg)

    folder = os.path.dirname(filepath)
    if folder:
        os.makedirs(folder, exist_ok=True)

    np.savez(filepath, parms=parms, num_inputs=num_inputs, degree=degree)
    print(f"train result save at {filepath}\n")


def load_train_result(filepath: str = "polynomial/train_result/model_weights.npz", *, force: bool=False) -> tuple[np.ndarray, int, list]:
    if not os.path.exists(filepath):
        if not force:
            return np.array([]), 0, []
        else:
            raise FileNotFoundError()
    
    with np.load(filepath) as data:
        return data["parms"], int(data["num_inputs"].item()), list(data["degree"])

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

