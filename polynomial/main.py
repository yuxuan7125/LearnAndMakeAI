import os
import numpy as np
from polynomial.core import *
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
        md_filepath = "polynomial/experiment/test.md"
        while cur_total < train_total:
            cur_total += 1
            # 讀取資料 & 整理資料
            train_data_filepath = "polynomial/train_data.csv"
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
            outputs = data[train_idx, -1]
            num_inputs = len(inputs_scale)
            degree = [i for i in range(4, 0, -1)]

            # 初始化資料
            parms = np.array([0.0] * (num_inputs * len(degree) + 1))
            features_list = []
            for i in range(num_inputs):
                for dg in degree:
                    features_list.append(inputs[:, i] ** dg)
            features_list.append(inputs[:, 0] ** 0)
            features = np.array(features_list).T

            # 學習率與訓練迴圈
            learning_rate = 0.3
            max_times = 1e10
            cur_times = 0
            cur_loss = 0
            pre_loss = 0
            delta_loss = 10.0**100
            while delta_loss >= 1e-6 and cur_times < max_times:
                cur_times += 1
                prediction = features @ parms
                error = prediction - outputs
                gradient = 2 * np.mean(features * error[:, None], axis=0)
                parms -= gradient * learning_rate
                cur_loss = np.mean(error**2)
                delta_loss = abs(cur_loss - pre_loss)
                pre_loss = cur_loss
                if cur_times % 10000 == 0:
                    print(f"cur_times = {cur_times} , loss = {cur_loss}")

            prediction = features @ parms
            error = prediction - outputs
            cur_loss = np.mean(error**2)

            print("\n訓練完成")
            save_train_result(parms, inputs_scale, degree)

            # 儲存資料
            test_loss = get_loss(data[test_idx])
            save_result_to_md(md_filepath, (cur_total), cur_times, cur_loss, test_loss)
            print(f"cur_times={cur_times}  cur_loss={cur_loss}  test_loss={test_loss}\n")
            if cur_loss != np.inf:
                result.append([cur_times, cur_loss, test_loss])
        result_np = np.mean(result, axis=0)
        save_result_to_md(md_filepath, -1, result_np[0], result_np[1], result_np[2])


if __name__ == "__main__":
    while True:
        main()