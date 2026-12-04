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

            # 初始化資料

            


if __name__ == "__main__":
    while True:
        main()