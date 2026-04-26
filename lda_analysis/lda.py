import pandas as pd

import matplotlib.pyplot as plt


import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
from gensim.models import TfidfModel
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.models import CoherenceModel

def return_preprocessed_data():
    df = pd.read_csv(r"E:\myProgramme\nlp\Amazon_Reviews.csv",engine='python')#load df with python engine to avoid error
    df = df.dropna(subset=['Review Text'])
    df['Review Text'] = df['Review Text'].astype(str)
    df = df[df['Review Text'].str.strip() != ''] # Remove empty reviews



    docs = list(df['Review Text'])
    stop_words = set(stopwords.words('english'))#Remove stop words and punctuation, and lemmatize the words
    lemmatizer = WordNetLemmatizer()


    docs = [
        [
            lemmatizer.lemmatize(word.lower())
            for word in re.findall(r'\b\w+\b', text)
            if word.lower() not in stop_words and len(word) > 2
        ]
        for text in docs
    ]

    temp_docs = []
    for doc in docs:
        if(len(doc) == 0 or doc == None):
            continue
        temp_docs.append(doc)
    docs = temp_docs


    dictionary  = Dictionary(docs)
    corpus = [dictionary.doc2bow(doc) for doc in docs]
    punctuations = ['.','!',';',':']
    num_topics = [5,10,15,20,25,30,]
    return corpus, dictionary, docs, num_topics
    
def train_model(corpus, dictionary, texts, topic_range, passes=40, iterations=50):
    
    best_model = None
    best_coherence = -1
    best_num_topics = 0
    coherence_scores = []

    for k in topic_range:
        print(f"Training LDA with {k} topics...")

        lda_model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            passes=passes,
            iterations=iterations,   # ✅ fixed
            random_state=42
        )

        coherence_model = CoherenceModel(
            model=lda_model,
            texts=texts,            # ✅ fixed
            dictionary=dictionary,
            coherence='c_v'
        )

        coherence = coherence_model.get_coherence()
        coherence_scores.append((k, coherence))

        print(f"Topics: {k}, Coherence: {coherence:.4f}")

        if coherence > best_coherence:
            best_coherence = coherence
            best_model = lda_model
            best_num_topics = k

    
    print("\nBest Model:")
    print(f"Num Topics = {best_num_topics}, Coherence = {best_coherence:.4f}")

    best_model.save("best_lda_model.model")


    
    topics = [x[0] for x in coherence_scores]
    coherences = [x[1] for x in coherence_scores]

    plt.plot(topics, coherences)
    plt.xlabel("Number of Topics")
    plt.ylabel("Coherence Score")
    plt.title("LDA Topic Tuning")
    plt.show()

    return best_model, coherence_scores

print('Start Training ')
def main():
    corpus, dictionary, docs, num_topics = return_preprocessed_data()
    best_models,scores = train_model(corpus, dictionary, docs, num_topics)


if __name__ == "__main__":
    main()