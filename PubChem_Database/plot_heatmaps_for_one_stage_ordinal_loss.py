import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. FIXED: Fully populated matrix using the exact values from your uploaded image
classes = ["n.a.", "A", "B", "C", "D", "E"]
A = pd.read_csv("Confusion_matrices_for_inhalation.csv")
A = pd.read_csv("Confusion_matrices_for_skin_local.csv")
A = pd.read_csv("Confusion_matrices_for_skin_sys.csv")

classes = ["B", "C", "D", "E"]
A = pd.read_csv("Confusion_matrices_for_eye.csv")

matrix_data = matrix_data = np.array(A.iloc[(A.shape[0]-len(classes)):A.shape[0],(A.shape[1]-len(classes)):A.shape[1]])

# 2. CALCULATE PERCENTAGES ALONG ROWS (True Class Total = 100%)
row_sums = matrix_data.sum(axis=1, keepdims=True)
matrix_percentages = (matrix_data / row_sums) * 100

# 3. CONSTRUCT HIGH-RESOLUTION DISPLAY CANVAS
plt.figure(figsize=(10, 8), dpi=300)

# Configure custom text annotations combining raw counts and row percentages
labels = np.array([
    [f"{count}\n({pct:.1f}%)" for count, pct in zip(row_cnt, row_pct)]
    for row_cnt, row_pct in zip(matrix_data, matrix_percentages)
])

# 4. PLOT SEABORN HEATMAP WITH SCIENTIFIC STYLING
ax = sns.heatmap(
    matrix_percentages, 
    annot=labels, 
    fmt="", 
    cmap="Blues", 
    cbar_kws={'label': 'Classification Rate per True Class (%)'},
    xticklabels=classes, 
    yticklabels=classes,
    linewidths=1.5,
    linecolor='white',
    square=True
)

# 5. POLISH AXIS LABELS TO TOXICOLOGICAL STANDARDS
ax.set_title("Single-Stage GCN Confusion Matrix: Eye Damage Endpoint\n(External Test Set Prediction Profiles)", 
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel("Predicted Hazard Band", fontsize=11, fontweight='bold', labelpad=12)
ax.set_ylabel("True Experimental Hazard Band", fontsize=11, fontweight='bold', labelpad=12)

plt.xticks(fontsize=10, fontweight='bold')
plt.yticks(fontsize=10, fontweight='bold', rotation=0)

# Adjust plot edges cleanly to prevent cutting off text annotations
plt.tight_layout()

# 6. EXPORT PLOT DIRECTLY TO WORKSPACE FOLDER
output_chart = "GCN_Eye_Damage_External_Test_Heatmap.png"
plt.savefig(output_chart, dpi=300, bbox_inches="tight")
plt.close()

print(f"Publication-ready heatmap successfully generated and saved to: {output_chart}")
