import os
import numpy as np
from core import *
import pandas as pd
import random
import sys

def ask() -> int:
    while True:
        print("""請選擇：
0 結束
1 預測答案
2 訓練模型\n""")
        try:
            choice = int(input(""))
            print("\n")
            if choice in [0,1,2]:
                return choice
            print("選擇錯誤\n")
        except ValueError:
            print("選擇錯誤\n")

def main():
    choice = ask() if check_train_result() else 2
    if choice == 0:
        sys.exit("結束")
    if choice == 1:
        predict()
    if choice == 2:
        train_total = int(input("train_total = "))
        cur_total = 0
        result = []
        md_filepath = "neural_network/experiment/test.md"
        while cur_total < train_total:
            cur_total += 1
            # 讀取資料 & 整理資料
            train_data_filepath = "neural_network/train_data.csv"
            # train_data_filepath = str(input("訓練檔案(.csv)："))
            # if not os.path.exists(train_data_filepath):
            make_train_data(train_data_filepath)
            data = pd.read_csv(train_data_filepath, header=None).to_numpy(dtype=float)

            num_data = len(data)
            data_idx = [random.choices([0,1], weights=[20,80])[0] for i in range(num_data)]
            train_idx = []
            test_idx = []
            for i in range(num_data):
                if data_idx[i]:
                    train_idx.append(i)
                else:
                    test_idx.append(i)

            pre_inputs = data[train_idx, :-1]
            inputs_scale = np.max(np.abs(pre_inputs), axis=0)
            inputs_scale[inputs_scale == 0] =1
            inputs = pre_inputs / inputs_scale
            outputs = data[train_idx, -1].reshape(-1,1)

            # 初始化資料
            # 2x3x1
            # W1 = np.random.randn(2,3)
            # B1 = np.zeros(3)
            # W2 = np.random.randn(3,1)
            # B2 = np.zeros(1)
            act_fc = ["ReLU", "ReLU", "reverse_ReLU", ""]
            size = [2,10,10,10,1]
            W = []
            B = []
            for i in range(len(size)-1):
                W.append(np.random.randn(size[i], size[i+1]))
                B.append(np.zeros(size[i+1]))

            # 訓練迴圈
            max_times = 1e6
            cur_times = 0
            learning_rate = 0.0001
            cur_loss = 0.0
            pre_loss = 0.0
            delta_loss = 1.0
            while delta_loss >= 1e-6 and cur_times < max_times:
                cur_times += 1

                # 前向傳播
                # Z1 = inputs @ W1 + B1
                # H1 = np.maximum(0, Z1)
                # Y = H1 @ W2 + B2
                history = [inputs]
                for i in range(len(W)):
                    history.append(history[-1] @ W[i] +B[i])
                    if act_fc[i] == "ReLU":
                        history.append(np.maximum(0,history[-1]))
                    if act_fc[i] == "reverse_ReLU":
                        history.append(np.minimum(0,history[-1]))
                Y = history[-1]
                history.pop()

                # 計算loss
                error = Y - outputs
                cur_loss = np.mean(error**2)

                # 計算梯度 (反向傳播)
                dY = 1/len(outputs) * 2 * error
                # dW2 = H1.T @ dY
                # dB2 = np.sum(dY, axis=0)
                # dH1 = dY @ W2.T
                # dZ1 = dH1 * (Z1 > 0)
                # dW1 = inputs.T @ dZ1
                # dB1 = np.sum(dZ1, axis=0)

                d = dY
                dW = [0.0] * len(W)
                dB = [0.0] * len(B)
                for i in range(len(W)-1, -1, -1):
                    if act_fc[i] == "ReLU":
                        d = d * (history[-1] > 0)
                        history.pop()
                        dW[i] = history[-1].T @ d
                        history.pop()
                        dB[i] = np.sum(d, axis=0)
                    elif act_fc[i] == "reverse_ReLU":
                        d = d * (history[-1] < 0)
                        history.pop()
                        dW[i] = history[-1].T @ d
                        history.pop()
                        dB[i] = np.sum(d, axis=0)
                    else:
                        dW[i] = history[-1].T @ d
                        history.pop()
                        dB[i] = np.sum(d, axis=0)
                    d = d @ W[i].T     

                # 更新參數
                # W2 -= learning_rate * dW2
                # B2 -= learning_rate * dB2
                # W1 -= learning_rate * dW1
                # B1 -= learning_rate * dB1
                work_neural = 0
                for i in range(len(W)):
                    W[i] -= learning_rate * dW[i]
                    B[i] -= learning_rate * dB[i]
                    work_neural += np.sum(np.any(dW[i] != 0, axis=0))

                delta_loss = abs(cur_loss - pre_loss)
                pre_loss = cur_loss

                if cur_times % 1000 == 0:
                    print(f"cur_times = {cur_times}, loss = {cur_loss}, work_neural = {work_neural}")

            save_train_result(W, B, act_fc, inputs_scale)
            train_loss = get_loss(data[train_idx, :])
            test_loss = get_loss(data[test_idx, :])
            print(f"\nloss差值 = {abs(train_loss - test_loss)}\n")

            save_result_to_md(md_filepath, cur_total, cur_times, train_loss, test_loss)
            if cur_loss != np.inf:
                result.append([cur_times, cur_loss, test_loss])
        result_np = np.mean(result, axis=0)
        save_result_to_md(md_filepath, -1, result_np[0], result_np[1], result_np[2])
            
            


if __name__ == "__main__":
    while True:
        main()