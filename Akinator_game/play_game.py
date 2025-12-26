import pickle, pandas as pd

# lode model
with open("model.pkl", "rb") as f:
  model = pickle.load(f)

feature = ["male", "alive", "politician", "cricketer", "singer", "actor"]

answer = {}

print("Think of a person. Answer with 1 (Yes) or 0 (No)\n")

for f in feature:
  answer[f] = int(input(f"Is the person {f}? (1/0): "))

df = pd.DataFrame([answer])
prediction = model.predict(df)

print("\n🤖 I guess:", prediction[0])
print(answer)
print(df)
