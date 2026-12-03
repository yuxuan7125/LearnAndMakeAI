import random
import pandas as pd
import os


def make_train_data(filepath: str="train_data/train_data.csv", amount: int=30, rd_noise = 0) -> None:
    data = []

    for z in range (1):
        for y in range(amount):
            for x in range(amount):

                rd = random.randint(1,1)
                if rd!=1 :
                    continue

                ans = x**3 + 3*x - 2*y**2 + y - 3

                noise = random.randint(-rd_noise,rd_noise)
                ans += noise

                data.append([x,y,ans])

    folder = os.path.dirname(filepath)
    if folder:
        os.makedirs(folder, exist_ok=True)

    pd.DataFrame(data).to_csv(filepath, index=None, header=None)