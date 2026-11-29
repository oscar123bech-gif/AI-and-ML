
import pandas as pd

csv = pd.read_csv(r"C:\Users\oscar\OneDrive\Desktop\ML and AI\RestaurantRecommendationDataset.csv")
csv.info()

c = csv["Aggregate rating"].mean()
m = csv["Votes"].quantile(0.9)
marks = csv[csv["Votes"] > m]
print(marks)
print(m)

def score(marks):
    V = marks["Votes"]
    R = marks["Aggregate rating"]
    score = V/(V+m)*R+(m/(m+V)*c)
    return(score)

marks["score"] = marks.apply(score, axis=1)
print(marks["score"])

scoresorted = marks.sort_values("score", ascending=False).head(20)
print(scoresorted[["Restaurant Name", "Votes", "Aggregate rating", "score"]])

