import pandas as pd

df = pd.read_csv('data/raw/merged_electronics_dataset.csv')
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())
print(df.head(10))