import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt


# Task 1: Tips Dataset Analysis

# Load the "tips" dataset
tips = sns.load_dataset("tips")

# Summary 1: Average total bill by day and time
avg_bill = tips.groupby(["day", "time"])["total_bill"].mean().reset_index()

# Summary 2: Maximum tip by smoker status
max_tip = tips.groupby("smoker")["tip"].max().reset_index()

# Display summary tables
print("Average Total Bill by Day and Time:")
print(avg_bill)
print("\nMaximum Tip by Smoker Status:")
print(max_tip)

# Visualization 1: Average Total Bill by Day and Time
plt.figure(figsize=(8, 5))
sns.barplot(data=avg_bill, x="day", y="total_bill", hue="time")
plt.title("Average Total Bill by Day and Time")
plt.ylabel("Average Total Bill")
plt.xlabel("Day")
plt.tight_layout()
plt.show()

# Task 2: Penguins Dataset Analysis

# Load the "penguins" dataset
penguins = sns.load_dataset("penguins")

# Select numeric columns and compute correlation
num_cols = penguins.select_dtypes(include='number')
corr = num_cols.corr()

# Display correlation matrix
print("\nCorrelation Matrix:")
print(corr)

# Visualization 2: Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Heatmap of Penguins Dataset")
plt.tight_layout()
plt.show()

# Interpretation (Typical Output):
print("\nInterpretation:")
print("Typically, the strongest positive correlation is between 'flipper_length_mm' and 'body_mass_g'.")
print("This suggests that penguins with longer flippers tend to have higher body mass.")
