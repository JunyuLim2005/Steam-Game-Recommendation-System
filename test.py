import pandas as pd

df = pd.read_csv("games.csv")

print("Total games:", len(df))

print(df[df["AppID"] == 570])