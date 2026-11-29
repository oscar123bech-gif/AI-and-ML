import pandas as pd

csv = pd.read_csv("movies_metadata.csv")

csv.info()

from sklearn.feature_extraction.text import TfidfVectorizer
TFIDF = TfidfVectorizer(stop_words="english")
print(TFIDF)
csv["overview"] = csv["overview"].fillna("")
moviemetrics = TFIDF.fit_transform(csv["overview"])
print(moviemetrics.shape)
print(moviemetrics[0:10,0:10])

