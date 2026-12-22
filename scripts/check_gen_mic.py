import pandas as pd

df = pd.read_csv("Dataset/Dataset/data_map.csv")
gen = df[df["Antibiotic"].str.lower() == "gentamicin"]
print("Actual MIC distribution:")
print(gen["Actual MIC"].value_counts())
print("\nPredicted MIC distribution:")
print(gen["Predicted MIC"].value_counts())
