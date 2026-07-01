import os
import glob
import re
import numpy as np
import pandas as pd
import laspy
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

las_folder = "files/sample_data_HeliALS" 
csv_path = "files/final-segments-with-species.csv"
output_accuracy = "output/2_accuracy.txt"

species_map = {
    1: "Pine", 2: "Spruce", 3: "Birch", 4: "Maple", 5: "Aspen",
    6: "Rowan", 7: "Oak", 8: "Linden", 9: "Alder"
}

print("Loading ground truth dataset...")
df_gt = pd.read_csv(csv_path)

print(f"Original CSV entries: {len(df_gt)}")
df_gt = df_gt[df_gt['profile_category_name'] == 'Single tree']
print(f"Cleaned entries (Single Trees Only): {len(df_gt)}")

features = []
las_files = glob.glob(os.path.join(las_folder, "*.las"))

print(f"Processing {len(las_files)} 3D tree segments...")

for las_path in las_files:
    filename = os.path.basename(las_path)
    match = re.search(r'_(\d+)\.las$', filename)
    if not match:
        continue
    seg_id = int(match.group(1))
    
    if seg_id not in df_gt['segment_id'].values:
        continue
    
    try:
        las = laspy.read(las_path)
        
        r_vals = np.array(las.red, dtype=float)
        g_vals = np.array(las.green, dtype=float)
        b_vals = np.array(las.blue, dtype=float)
        
        mean_r = np.mean(r_vals)
        mean_g = np.mean(g_vals)
        mean_b = np.mean(b_vals)
        
        total_rgb = mean_r + mean_g + mean_b
        r_ratio = mean_r / total_rgb if total_rgb > 0 else 0
        g_ratio = mean_g / total_rgb if total_rgb > 0 else 0
        b_ratio = mean_b / total_rgb if total_rgb > 0 else 0
        
        std_r = np.std(r_vals)
        std_g = np.std(g_vals)
        std_b = np.std(b_vals)
        
        z_vals = np.array(las.z, dtype=float)
        z_std = np.std(z_vals) 
        
        mean_return = np.mean(las.return_number)
        
        features.append({
            "segment_id": seg_id,
            "Ch1_1550nm_mean": mean_r,
            "Ch2_905nm_mean": mean_g,
            "Ch3_532nm_mean": mean_b,
            "Ratio_Red": r_ratio,
            "Ratio_Green": g_ratio,
            "Ratio_Blue": b_ratio,
            "Texture_Red": std_r,
            "Texture_Green": std_g,
            "Texture_Blue": std_b,
            "Crown_Roughness_Z": z_std,
            "Mean_Return_Num": mean_return
        })
    except Exception as e:
        print(f"Error reading {filename}: {e}")

df_features = pd.DataFrame(features)

df_dataset = pd.merge(df_features, df_gt[['segment_id', 'species_code', 'height']], on='segment_id')
df_dataset['species_name'] = df_dataset['species_code'].map(species_map)

print(f"Dataset ready. Total matched high-quality samples: {len(df_dataset)}")

feature_columns = [
    "Ch1_1550nm_mean", "Ch2_905nm_mean", "Ch3_532nm_mean",
    "Ratio_Red", "Ratio_Green", "Ratio_Blue",
    "Texture_Red", "Texture_Green", "Texture_Blue",
    "Crown_Roughness_Z", "Mean_Return_Num",
    "height" 
]

X = df_dataset[feature_columns]
y = df_dataset["species_code"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

classifier = RandomForestClassifier(
    n_estimators=300, 
    max_depth=15,
    class_weight="balanced", 
    random_state=42
)
classifier.fit(X_train, y_train)

y_pred = classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

with open(output_accuracy, "w", encoding="utf-8") as f:
    f.write("==================================================\n")
    f.write("MULTISPECTRAL LIDAR TREE CLASSIFICATION REPORT\n")
    # Captures current runtime timestamp automatically
    f.write(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("==================================================\n\n")
    
    f.write(f"OPTIMIZED MODEL ACCURACY: {accuracy * 100:.2f}%\n\n")
    
    f.write("Detailed Performance Metrics:\n")
    unique_codes = sorted(y_test.unique())
    target_names = [species_map[code] for code in unique_codes]
    
    # Write the standard scikit-learn text matrix table straight to file
    f.write(classification_report(y_test, y_pred, target_names=target_names))
    f.write("\n==================================================\n")

unique_codes = sorted(y_test.unique())
target_names = [species_map[code] for code in unique_codes]
print(classification_report(y_test, y_pred, target_names=target_names))

plt.figure(figsize=(10, 7))

for code, name in species_map.items():
    sub_set = df_dataset[df_dataset['species_code'] == code]
    if not sub_set.empty:
        plt.scatter(sub_set['Ratio_Red'], sub_set['Ratio_Green'], label=name, alpha=0.7, edgecolors='none')

plt.title("Multispectral LiDAR Tree Clusters (Normalized Ratios)")
plt.xlabel("Red Ratio (1550 nm)")
plt.ylabel("Green Ratio (905 nm)")
plt.legend(title="Tree Species")
plt.grid(True, linestyle='--', alpha=0.5)

plt.savefig("output/2_multispectral_tree_cluster.png", dpi=300)
plt.show()