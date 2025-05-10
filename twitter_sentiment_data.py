import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

file_path = 'twitter_training.csv'
df = pd.read_csv(file_path, encoding='latin1')

df.head()

df.columns = ['Tweet_ID', 'Entity', 'Sentiment', 'Text']
df = df[['Entity', 'Sentiment', 'Text']]

df.dropna(inplace=True)

def get_polarity(text):
    return TextBlob(text).sentiment.polarity
analyzer = SentimentIntensityAnalyzer()
def get_sentiment_vader(text):
    return analyzer.polarity_scores(text)['compound']

df['Polarity'] = df['Text'].apply(get_polarity)
df['VADER_Score'] = df['Text'].apply(get_sentiment_vader)
sentiment_mapping = {'Positive': 1, 'Negative': -1, 'Neutral': 0}
df['Sentiment_Score'] = df['Sentiment'].map(sentiment_mapping)

plt.figure(figsize=(8, 5))
sns.countplot(x=df['Sentiment'], palette='coolwarm')
plt.title('Sentiment Distribution')
plt.show()

positive_text = ' '.join(df[df['Sentiment'] == 'Positive']['Text'])
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(positive_text)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Most Common Words in Positive Tweets:')
plt.show()

plt.figure(figsize=(10, 5))
sns.scatterplot(x=df.index, y=df['Polarity'], hue=df['Sentiment'], palette='coolwarm')
plt.axhline(0, color='Orange', linestyle='dashed')
plt.title('Sentiment Polarity Distribution:')
plt.show()