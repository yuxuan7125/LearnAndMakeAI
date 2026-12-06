import os
import numpy as np
from neural_network.core import *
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
    choice = ask()
    # choice = ask() if check_train_result() else 2
    if choice == 0:
        sys.exit("結束")
    # if choice == 1:
    #     predict()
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
            inputs_scale = np.max(pre_inputs, axis=0)
            inputs = pre_inputs / inputs_scale
            outputs = data[train_idx, -1].reshape(-1,1)
            num_inputs = len(inputs_scale)

            # 初始化資料
            # 2x3x1
            W1 = np.random.randn(2,3)
            B1 = np.zeros(3)
            W2 = np.random.randn(3,1)
            B2 = np.zeros(1)

            # 訓練迴圈
            max_times = 1e6
            cur_times = 0
            learning_rate = 0.0001
            while cur_times < max_times:
                cur_times += 1

                # 前向傳播
                Z1 = inputs @ W1 + B1
                H1 = np.maximum(0, Z1)
                Y = H1 @ W2 + B2

                # 計算loss
                error = Y - outputs
                loss = np.mean(error**2)

                # 計算梯度 (反向傳播)
                dY = 1/len(outputs) * 2 * error
                dW2 = H1.T @ dY
                dB2 = np.sum(dY, axis=0)
                dH1 = dY @ W2.T
                dZ1 = dH1 * (Z1 > 0)
                dW1 = inputs.T @ dZ1
                dB1 = np.sum(dZ1, axis=0)

                # 更新參數
                W2 -= learning_rate * dW2
                B2 -= learning_rate * dB2
                W1 -= learning_rate * dW1
                B1 -= learning_rate * dB1

                if cur_times % 1000 == 0:
                    print(f"loss = {loss}")
                    print(f"有效神經元數 = {np.sum(np.any(H1 > 0, axis=0))}")

            # predict
            test_input = [0, 0]
            test_input[0] = int(input("x1 = "))
            test_input[1] = int(input("x2 = "))
            test_input = np.array(test_input, dtype=float).reshape(-1,2)
            test_input /= inputs_scale
            Z1 = test_input @ W1 + B1
            H1 = np.maximum(0, Z1)
            Y = H1 @ W2 + B2
            print(f"Y = {Y}")

            


if __name__ == "__main__":
    while True:
        main()