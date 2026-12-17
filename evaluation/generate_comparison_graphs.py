
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# File paths
input_file = "evaluation/final_test_results/test_summary_metrics.csv"
output_dir = "evaluation/final_test_results/graphs"

os.makedirs(output_dir, exist_ok=True)

# Read final test results
df = pd.read_csv(input_file)

metrics = {
    "Mean_Dice": "Dice Score",
    "Mean_Precision": "Precision",
    "Mean_Recall": "Recall",
    "Mean_IoU": "IoU"
}

models = df["Model"].tolist()
model_names = ["V2 - DiceCE", "V3 - DiceFocal"]

# Generate individual comparison graphs
for column, title in metrics.items():

    values = df[column].tolist()

    plt.figure(figsize=(8, 5))

    bars = plt.bar(model_names, values, width=0.5)

    plt.title(f"{title} Comparison - Final Test Results")
    plt.ylabel(title)
    plt.xlabel("Models")
    plt.ylim(0, max(values) * 1.25)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=10
        )

    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    filename = f"{column.lower()}_comparison.png"
    plt.savefig(
        os.path.join(output_dir, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# Generate combined comparison graph
metric_names = list(metrics.values())
v2_values = df.iloc[0][list(metrics.keys())].values.astype(float)
v3_values = df.iloc[1][list(metrics.keys())].values.astype(float)

x = np.arange(len(metric_names))
width = 0.35

plt.figure(figsize=(10, 6))

bars1 = plt.bar(x - width / 2, v2_values, width, label=model_names[0])
bars2 = plt.bar(x + width / 2, v3_values, width, label=model_names[1])

plt.title("Overall Model Performance Comparison")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")
plt.xticks(x, metric_names)
plt.ylim(0, max(v2_values.max(), v3_values.max()) * 1.25)

plt.bar_label(bars1, fmt="%.4f", padding=3, fontsize=8)
plt.bar_label(bars2, fmt="%.4f", padding=3, fontsize=8)

plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "overall_model_comparison.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nAll comparison graphs generated successfully!")

print("\nSaved graphs:")
for filename in os.listdir(output_dir):
    print(os.path.join(output_dir, filename))
