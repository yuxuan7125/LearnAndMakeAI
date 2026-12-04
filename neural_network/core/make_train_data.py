import random
import pandas as pd
import os


def make_train_data(filepath: str, amount: int=30, rd_noise = 1) -> None:
    data = []

    for z in range (1):
        for y in range(-amount,amount):
            for x in range(-amount,amount):

                rd = random.randint(1,3)
                if rd!=1 :
                    continue

                if x > 0:
                    ans = x**2 + y + 5
                else:
                    ans = 2*x + 3*y - 5

                noise = random.randint(-rd_noise,rd_noise)
                ans += noise

                data.append([x,y,ans])

    folder = os.path.dirname(filepath)
    if folder:
        os.makedirs(folder, exist_ok=True)

    pd.DataFrame(data).to_csv(filepath, index=None, header=None)