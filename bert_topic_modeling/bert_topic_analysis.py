import pandas as pd
import itertools
import matplotlib.pyplot as plt

from gensim.corpora import Dictionary
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from gensim.models import CoherenceModel
from nltk.tokenize import word_tokenize
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS


review_stopwords = [
    "product", "item", "amazon", "purchase", "purchased",
    "buy", "bought", "use", "used", "using",
    "good", "great", "nice", "love", "like",
    "quality", "really", "very"
]


def return_preprocessed_data():
    df = pd.read_csv(r"E:\myProgramme\nlp\bert_topic_modeling\Amazon_Reviews.csv",engine='python')#load df with python engine to avoid error
    df = df.dropna(subset=['Review Text'])
    df['Review Text'] = df['Review Text'].astype(str)
    df = df[df['Review Text'].str.strip() != ''] # Remove empty reviews

    docs = list(df['Review Text'])
    docs = [doc.lower() for doc in docs if doc.strip() != '' and doc.lower()!='review text not found'] # Remove empty reviews
    all_stopwords = list(ENGLISH_STOP_WORDS.union(review_stopwords))
    vectorizer_model = CountVectorizer(
        stop_words=all_stopwords,
        ngram_range=(1, 2),
        min_df=10,
        max_df = 0.85
    )
    return docs,vectorizer_model



def get_topic_words(topic_model, top_n=10):
    topics = []

    for topic_id, words in topic_model.get_topics().items():
        if topic_id == -1:
            continue

        topics.append([word for word, _ in words[:top_n]])

    return topics

def preprocess_for_coherence():
    df = pd.read_csv(r"E:\myProgramme\nlp\bert_topic_modeling\Amazon_Reviews.csv",engine='python')#load df with python engine to avoid error
    df = df.dropna(subset=['Review Text'])
    df['Review Text'] = df['Review Text'].astype(str)
    df = df[df['Review Text'].str.strip() != ''] # Remove empty reviews

    docs = list(df['Review Text'])
    docs = [doc.lower() for doc in docs if doc.strip() != '' and doc.lower()!='review text not found'] # Remove empty reviews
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
    num_topics = [10,15,20]
    return corpus, dictionary, docs, num_topics


def train_bert_topic(corpus,n_neighbors,min_dist,min_cluster_size,vectorizer_model):
    
    umap_model = UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric='cosine'
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric='euclidean',
        prediction_data=True
    )
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        calculate_probabilities=False,
        verbose=False,
        vectorizer_model=vectorizer_model
    )
    print('start training')
    topics, probs = topic_model.fit_transform(corpus)
    # Compute a simple coherence-like metric: mean topic diversity
    topic_info = topic_model.get_topic_info()
    num_topics = len(topic_info) - 1  # excluding -1 (outliers)
    valid_topics = topic_info[topic_info.Topic!=-1]
    num_topics = len(valid_topics)
    outliers = topic_info[topic_info.Topic == -1]["Count"]
    outliers = outliers.values[0] if len(outliers) > 0 else 0
    corpa, dictionary,docs,num_topics = preprocess_for_coherence()
    coherence_model = CoherenceModel(
        topics  = get_topic_words(topic_model),
        texts   = docs,
        dictionary = dictionary,
        coherence= 'c_v',
    )
    return topic_model,coherence_model.get_coherence()
    

def train_bert_model():
    docs,vectorizer_model = return_preprocessed_data()
    best_score = -1
    best_model = None
    pararm_grid = {
        "umap_n_neighbous" : [15],
        "umap_min_dist" : [0.0],
        "hdbscan_min_cluster_size" : [10]

    }
    for neighbours,u_map_dist,cluster_size in itertools.product(pararm_grid['umap_n_neighbous'],pararm_grid['umap_min_dist'],pararm_grid['hdbscan_min_cluster_size']):
        topic_model,score = train_bert_topic(docs,neighbours,u_map_dist,cluster_size,vectorizer_model)
        print(f"Neighbors: {neighbours}, Min Dist: {u_map_dist}, Cluster Size: {cluster_size}, Coherence Score: {score:.4f}")
        if(score > best_score):
            best_score = score
            best_model = topic_model

    print(f"Best Coherence Score: {best_score:.4f}")
    best_model.save("best_bert_topic_model")


def main():
    train_bert_model()

if __name__ == "__main__":
    main()

