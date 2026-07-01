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

# ตั้งค่า path
las_folder = "files/sample_data_HeliALS" 
csv_path = "files/final-segments-with-species.csv"
output_accuracy = "output/1_accuracy.txt"

# Mapping id ตาม data จริง
species_map = {
    1: "Pine", 2: "Spruce", 3: "Birch", 4: "Maple", 5: "Aspen",
    6: "Rowan", 7: "Oak", 8: "Linden", 9: "Alder"
}

# ดึงข้อมูล ground truth มาเก็บไว้ในรูปแบบ Dataframe
print("Loading ground truth dataset...")
df_gt = pd.read_csv(csv_path)

# สร้าง list ไว้เก็บข้อมูลต้นไม้แต่ละต้น
features = []

# ดึง las file ทั้งหมดจากโฟลเดอร์ (1 las file = ต้นไม้ 1 ต้น)
las_files = glob.glob(os.path.join(las_folder, "*.las"))

print(f"Processing {len(las_files)} 3D tree segments...")

for las_path in las_files:
    filename = os.path.basename(las_path)
    
    # จับคู่ las file กับ ground truth จาก id ที่มีอยู่ในชื่อไฟล์
    match = re.search(r'_(\d+)\.las$', filename)
    if not match:
        continue
    seg_id = int(match.group(1))
    
    try:
        # เริ่มอ่าน las file
        las = laspy.read(las_path)
        
        # ดึงข้อมูลจากแชนแนบ rgb มาเก็บไว้ในตัวแปล (ซึ่งที่จริงไม่ใช่ rgb จริงๆ จากกล้องถ่ายรูป)
        # Channel 1 (Red) = 1550 nm, Channel 2 (Green) = 905 nm, Channel 3 (Blue) = 532 nm
        mean_red = np.mean(las.red)
        mean_green = np.mean(las.green)
        mean_blue = np.mean(las.blue)
        
        # เก็บข้อมูลที่ดึงมาได้ไว้ใน features
        features.append({
            "segment_id": seg_id,
            "Ch1_1550nm": mean_red,
            "Ch2_905nm": mean_green,
            "Ch3_532nm": mean_blue
        })
    except Exception as e:
        print(f"Error reading {filename}: {e}")

# นำ feature ที่เก็บไว้เป็น list มาเก็บไว้ในรูปแบบ Dataframe
df_features = pd.DataFrame(features)

# นำข้อมูลต้นไม้ที่แยกออกมา มา join กับข้อมูล ground truth
df_dataset = pd.merge(df_features, df_gt[['segment_id', 'species_code']], on='segment_id')
df_dataset['species_name'] = df_dataset['species_code'].map(species_map)

print(f"Dataset ready. Total matched samples: {len(df_dataset)}")

# เข้าสู่ขั้นตอนการใช้ Machine Learning (ML) ในการสร้างโมเดลทำนายต้นไม้
# กำหนดคอลัมน์ X (input) และ y (target, label)
X = df_dataset[["Ch1_1550nm", "Ch2_905nm", "Ch3_532nm"]]
y = df_dataset["species_code"]

# แบ่งข้อมูล 80% สำหรับมาเทรนเพื่อสร้างโมเดล และ 20% ไว้ทดสอบ accuracy ของโมเดลที่สร้างขึ้น
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ใช้อัลกอริทึม Random Forest ในการ train model
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)

# ทำนายต้นไม้แต่ละต้นจากข้อมูล test ที่เราแยกออกมา 20% ว่าเป็นต้นไม้ชนิดไหน
y_pred = classifier.predict(X_test)

# คำนวณ accuracy ของโมเดล
accuracy = accuracy_score(y_test, y_pred)
with open(output_accuracy, "w", encoding="utf-8") as f:
    f.write("==================================================\n")
    f.write("MULTISPECTRAL LIDAR TREE CLASSIFICATION REPORT\n")
 
    f.write(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("==================================================\n\n")
    
    f.write(f"OPTIMIZED MODEL ACCURACY: {accuracy * 100:.2f}%\n\n")
    
    f.write("Detailed Performance Metrics:\n")
    unique_codes = sorted(y_test.unique())
    target_names = [species_map[code] for code in unique_codes]
    

    f.write(classification_report(y_test, y_pred, target_names=target_names))
    f.write("\n==================================================\n")

unique_codes = sorted(y_test.unique())
target_names = [species_map[code] for code in unique_codes]
print(classification_report(y_test, y_pred, target_names=target_names))

# นำผลลัพธ์ที่ได้มาพลอท
plt.figure(figsize=(10, 7))

for code, name in species_map.items():
    sub_set = df_dataset[df_dataset['species_code'] == code]
    if not sub_set.empty:
        plt.scatter(sub_set['Ch1_1550nm'], sub_set['Ch2_905nm'], label=name, alpha=0.7, edgecolors='none')

plt.title("3D Multispectral LiDAR Tree Species Clusters")
plt.xlabel("Channel 1 Intensity (1550 nm)")
plt.ylabel("Channel 2 Intensity (905 nm)")
plt.legend(title="Tree Species")
plt.grid(True, linestyle='--', alpha=0.5)

# บันทึกกราฟที่พลอทได้เก็บไว้ในรูปแบบภาพ png
plt.savefig("output/1_multispectral_tree_clusters.png", dpi=300)