# ===============================
# Project 3 - Correlation Heatmap & Pairplot
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load Dataset (CSV file)
df = pd.read_csv("Walmart_sales.csv")

print("First 5 rows:")
print(df.head())

# Step 2: Select only numeric columns
numeric_df = df.select_dtypes(include=[np.number])

print("\nNumeric Columns:")
print(numeric_df.columns)

# Step 3: Compute Pearson Correlation
correlation_matrix = numeric_df.corr(method='pearson')

print("\nCorrelation Matrix:")
print(correlation_matrix)

# Step 4: Create Heatmap (mask upper triangle)
plt.figure(figsize=(10,8))

mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

sns.heatmap(
    correlation_matrix,
    mask=mask,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("heatmap.png")
plt.show()

# Step 5: Pairplot
pairplot = sns.pairplot(numeric_df)
pairplot.savefig("pairplot.png")
plt.show()

print("\nProject 3 Completed Successfully!")