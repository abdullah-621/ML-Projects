import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

data = pd.read_csv("data.csv")

x = data.drop(["name"], axis=1)
y = data["name"]

# train model
model = DecisionTreeClassifier(criterion='entropy')
model.fit(x, y)

# save model
with open("model.pkl", "wb") as f:
  pickle.dump(model, f)

print("Model trained & saved")