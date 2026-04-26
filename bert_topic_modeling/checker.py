import pandas as pd

df = pd.read_csv(r"E:\myProgramme\nlp\bert_topic_modeling\Amazon_Reviews.csv",engine='python')#load df with python engine to avoid error
df = df.dropna(subset=['Review Text'])
df['Review Text'] = df['Review Text'].astype(str)
df = df[df['Review Text'].str.strip() != ''] # Remove empty reviews

docs = list(df['Review Text'])
print(len(docs))
docs = [doc for doc in docs if doc.strip() != '' and doc.lower()!='review text not found'] # Remove empty reviews

print(len(docs))