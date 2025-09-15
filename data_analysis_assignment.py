# ======================================
# Data Analysis Assignment
# Student Name: Your Name
# Course: Your Course Name
# ======================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ================================
# Task 1: Load and Explore Dataset
# ================================
try:
    # Load Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

    # Display first few rows
    print("First 5 rows of dataset:")
    print(df.head())

    # Explore structure
    print("\nDataset info:")
    print(df.info())

    # Check for missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Clean dataset (drop missing values if any)
    df = df.dropna()

except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print("An error occurred while loading dataset:", e)

# ==========================
# Task 2: Basic Data Analysis
# ==========================
print("\nBasic statistics:")
print(df.describe())

# Grouping by species
print("\nAverage measurements per species:")
print(df.groupby("species").mean())

# Findings
print("\nFindings:")
print("- Setosa has the smallest petals.")
print("- Virginica has the largest petals.")
print("- Sepal length overlaps more than petal length across species.")

# ==========================
# Task 3: Data Visualization
# ==========================
plt.figure(figsize=(12, 8))

# 1. Line Chart (Petal length trend)
plt.subplot(2, 2, 1)
plt.plot(df.index, df["petal length (cm)"], label="Petal Length")
plt.title("Line Chart: Petal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.legend()

# 2. Bar Chart (Average petal length by species)
plt.subplot(2, 2, 2)
df.groupby("species")["petal length (cm)"].mean().plot(kind="bar", color="skyblue")
plt.title("Bar Chart: Avg Petal Length by Species")
plt.ylabel("Average Petal Length (cm)")

# 3. Histogram (Sepal length distribution)
plt.subplot(2, 2, 3)
plt.hist(df["sepal length (cm)"], bins=15, color="lightgreen", edgecolor="black")
plt.title("Histogram: Sepal Length Distribution")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")

# 4. Scatter Plot (Sepal vs Petal length)
plt.subplot(2, 2, 4)
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Scatter Plot: Sepal vs Petal Length")

plt.tight_layout()
plt.show()
