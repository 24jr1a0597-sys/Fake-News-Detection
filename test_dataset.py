import pandas as pd

true = pd.read_csv("True.csv")
fake = pd.read_csv("Fake.csv")

print("REAL NEWS SAMPLE:")
print(true["text"][0])

print("\n" + "="*80 + "\n")

print("FAKE NEWS SAMPLE:")
print(fake["text"][0])