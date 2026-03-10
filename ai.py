import pandas as pd

df = pd.read_csv(
    r"D:\Unity\Project\AI\Ai Assignment\games.csv",
    sep=",",
    encoding="utf-8",
    index_col=False,
    engine="c"
)

df = df[[
    'AppID',
    'Name',
    'Genres',
    'Categories',
    'Tags',
    'About the game',
    'Positive',
    'Negative',
    'Price'
]]

df = df.dropna(subset=['Name','Genres'])

df['Tags'] = df['Tags'].fillna('')
df['Categories'] = df['Categories'].fillna('')
df['About the game'] = df['About the game'].fillna('')

print(df.head())
print(df.columns)