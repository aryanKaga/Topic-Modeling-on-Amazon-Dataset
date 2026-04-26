from gensim.models import LdaModel
import matplotlib.pyplot as plt
from wordcloud import WordCloud
lda_model = LdaModel.load('./best_lda_model.model')

topics = lda_model.show_topics(
    num_topics=-1,
    num_words=10,
    formatted=False
)





def plot_topic_distribution(lda_model, topic_id, num_words=20):
    topic = lda_model.show_topic(topic_id, topn=num_words)
    
    words = [w for w, _ in topic]
    probs = [p for _, p in topic]
    
    plt.figure()
    plt.bar(words, probs)
    plt.xticks(rotation=45)
    plt.xlabel("Words")
    plt.ylabel("Probability")
    plt.title(f"Topic {topic_id} Word Distribution")
    plt.tight_layout()
    plt.show()


def plot_wordcloud(lda_model,topic_id):
    topic = lda_model.show_topic(topic_id,topn = 20)
    word_freq = dict(topic)
    wc = WordCloud(width=800, height=400, background_color='white')
    wc.generate_from_frequencies(word_freq)
    plt.figure()
    plt.imshow(wc)
    plt.axis('off')
    plt.title(f"Topic {topic_id}")
    plt.show()



for topic_id, words in topics:
    print(f"\nTopic {topic_id}")
    for word, prob in words:
        print(f"{word}: {prob:.4f}")

    plot_topic_distribution(lda_model=lda_model,topic_id=topic_id)
    plot_wordcloud(lda_model=lda_model,topic_id=topic_id)



