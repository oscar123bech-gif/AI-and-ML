import pandas as pd

csv = pd.read_csv("movies_metadata.csv")

csv.info()

from sklearn.feature_extraction.text import TfidfVectorizer
TFIDF = TfidfVectorizer(stop_words="english")
print(TFIDF)