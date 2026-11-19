import pandas as pd

df = pd.read_csv("https://huggingface.co/datasets/maayan890/instagram-engagement-eda/resolve/main/Instagram_Analytics.csv")

print(df.head(10))          # ID-k mintázata
print(df.dtypes)
print(df.describe())        # statisztikák - gyanúsan kerek számok?
print(df.nunique())