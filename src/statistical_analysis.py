import pandas as pd
from pathlib import Path
from scipy.stats import f_oneway, kruskal

RESULTS_PATH = Path("results")

print("ALZHEIMER'S MRI STATISTICAL ANALYSIS")
print("-----------------------------------")

# Load image intensity data
df = pd.read_csv(RESULTS_PATH / "intensity_details.csv")

# Group image intensity values by category
groups = []

for category in df["Category"].unique():
    values = df.loc[
        df["Category"] == category,
        "Mean Intensity"
    ].dropna().values

    groups.append(values)
    print(f"{category}: {len(values)} images")

# One-way ANOVA test
f_stat, p_value = f_oneway(*groups)

print("\nONE-WAY ANOVA RESULTS")
print("---------------------")
print("F-statistic:", round(f_stat, 4))
print("P-value:", f"{p_value:.8f}")

# Kruskal-Wallis test
h_stat, kruskal_p = kruskal(*groups)

print("\nKRUSKAL-WALLIS RESULTS")
print("----------------------")
print("H-statistic:", round(h_stat, 4))
print("P-value:", f"{kruskal_p:.8f}")

# Save statistical results
results = pd.DataFrame({
    "Test": ["One-way ANOVA", "Kruskal-Wallis"],
    "Statistic": [f_stat, h_stat],
    "P-value": [p_value, kruskal_p]
})

results.to_csv(
    RESULTS_PATH / "statistical_analysis_results.csv",
    index=False
)

print("\nStatistical analysis completed!")
print("Results saved in results/statistical_analysis_results.csv")