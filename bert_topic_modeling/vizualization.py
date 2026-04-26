from bertopic import BERTopic
import plotly.io as pio

# -----------------------------
# Optional: Fix renderer issues
# -----------------------------
pio.renderers.default = "browser"   # Opens plots in browser

# -----------------------------
# Load BERTopic Model
# -----------------------------
topic_model = BERTopic.load("best_bert_topic_model")

# -----------------------------
# Get Topic Frequency Table
# -----------------------------
topic_info = topic_model.get_topic_info()
print(topic_info)

# -----------------------------
# Visualize Topic Distribution
# -----------------------------
fig1 = topic_model.visualize_barchart(top_n_topics=20)
fig1.show()
fig1.write_html("topic_distribution.html")

# -----------------------------
# Visualize Topic Overview
# -----------------------------
fig2 = topic_model.visualize_topics()
fig2.show()
fig2.write_html("topic_overview.html")

# -----------------------------
# Visualize Topic Hierarchy
# -----------------------------
fig3 = topic_model.visualize_hierarchy()
fig3.show()
fig3.write_html("topic_hierarchy.html")

# -----------------------------
# Visualize Topic Similarity Heatmap
# -----------------------------
fig4 = topic_model.visualize_heatmap()
fig4.show()
fig4.write_html("topic_heatmap.html")