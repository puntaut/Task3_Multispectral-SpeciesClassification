import os
import glob
import re
import numpy as np
import pandas as pd
import laspy
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

# ตั้งค่า path
las_folder = "/Users/punt/punt-CE/SKYVIV/Task3Multispectral-SpeciesClassification/Task3/full_data_HeliALS" 
csv_path = "/Users/punt/punt-CE/SKYVIV/Task3Multispectral-SpeciesClassification/Task3/final-segments-with-species.csv"
output_accuracy = "/Users/punt/punt-CE/SKYVIV/Task3Multispectral-SpeciesClassification/Task3/output/1_accuracy.txt"
output_plot = "/Users/punt/punt-CE/SKYVIV/Task3Multispectral-SpeciesClassification/Task3/output/1_multispectral_tree_clusters.png"

# Mapping id
species_map = {
    1: "Pine", 2: "Spruce", 3: "Birch", 4: "Maple", 5: "Aspen",
    6: "Rowan", 7: "Oak", 8: "Linden", 9: "Alder"
}

# ---------------------------------------------------------
# 1. 12-DIMENSION FEATURE EXTRACTION
# ---------------------------------------------------------
print("Loading ground truth dataset...")
df_gt = pd.read_csv(csv_path)
df_gt = df_gt[df_gt['profile_category_name'] == 'Single tree']
print(f"Filtered ground truth to {len(df_gt)} single trees.")

num_points = 8192 # Keeping high density!
point_clouds = []
labels_list = []
plot_features = [] 

las_files = glob.glob(os.path.join(las_folder, "*.las"))
print(f"Processing 3D tree segments (12 Dimensions, {num_points} points each)...")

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
        
        # Extract all 12 dimensions
        pts = np.vstack((
            las.x, las.y, las.z, 
            las.red, las.green, las.blue,
            las.intensity, las.return_number, las.number_of_returns,
            las.Amplitude, las.Reflectance, las.Deviation
        )).T
        
        plot_features.append({
            "segment_id": seg_id,
            "Ch1_1550nm": np.mean(las.red),
            "Ch2_905nm": np.mean(las.green),
            "species_code": df_gt[df_gt['segment_id'] == seg_id]['species_code'].values[0]
        })

        # Randomly sample to 8192 points
        if len(pts) >= num_points:
            idx = np.random.choice(len(pts), num_points, replace=False)
        else:
            idx = np.random.choice(len(pts), num_points, replace=True)
        sampled_pts = pts[idx, :]
        
        # Normalize XYZ coordinates (first 3 columns) into a unit sphere
        xyz = sampled_pts[:, :3]
        xyz = xyz - np.mean(xyz, axis=0) 
        max_dist = np.max(np.sqrt(np.sum(xyz**2, axis=1)))
        if max_dist > 0:
            xyz = xyz / max_dist 
        sampled_pts[:, :3] = xyz
        
        point_clouds.append(sampled_pts)
        labels_list.append(df_gt[df_gt['segment_id'] == seg_id]['species_code'].values[0])
        
    except Exception as e:
        print(f"Error reading {filename}: {e}")

X_data = np.array(point_clouds) # Shape: (Trees, 8192, 12)
y_data = np.array(labels_list) - 1 

# ---------------------------------------------------------
# 2. PROPER SPLITTING & NORMALIZATION (Leak-Free)
# ---------------------------------------------------------
# 1. First, do the split BEFORE any normalization
X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=42, stratify=y_data)

# 2. Calculate stats on X_train ONLY, and apply to both
for c in range(3, 12):
    mean_c = np.mean(X_train[:, :, c])
    std_c = np.std(X_train[:, :, c])
    
    # Apply to training data
    X_train[:, :, c] = (X_train[:, :, c] - mean_c) / (std_c + 1e-6)
    # Apply the exact same transformation to the test data
    X_test[:, :, c] = (X_test[:, :, c] - mean_c) / (std_c + 1e-6)

# 3. Transpose for PyTorch Conv1d: (Batch, Channels, Points)
X_train = X_train.transpose(0, 2, 1)
X_test = X_test.transpose(0, 2, 1)

print(f"Training Tensor shape: {X_train.shape}")
print(f"Testing Tensor shape: {X_test.shape}")

# 4. Create PyTorch datasets ONCE
train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))

# Batch size 16 should run perfectly on the Mac GPU
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# ---------------------------------------------------------
# 3. DEEP LEARNING MODEL (STANDARD POINTNET, 12 CHANNELS)
# ---------------------------------------------------------
class TreePointNet(nn.Module):
    def __init__(self, num_classes=9):
        super(TreePointNet, self).__init__()
        self.conv1 = nn.Conv1d(12, 64, 1) 
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
        self.dropout = nn.Dropout(p=0.3)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        
        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

# Hardware Selection
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
print(f"\n--- HARDWARE ACCELERATION ---")
print(f"Training on device: {device.type.upper()}")
print(f"-----------------------------\n")

class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
class_weights_tensor = torch.FloatTensor(class_weights).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

# ---------------------------------------------------------
# 4. ENSEMBLE TRAINING LOOP
# ---------------------------------------------------------
num_ensembles = 5 # Set to 1 for a quick run, change to 3 or 5 for max accuracy
epochs_per_model = 100 
total_batches = len(train_loader)

ensemble_probs = np.zeros((len(y_test), 9))

for ensemble_idx in range(num_ensembles):
    print(f"\n==================================================")
    print(f"TRAINING POINTNET MODEL {ensemble_idx + 1}/{num_ensembles}")
    print(f"==================================================")
    
    model = TreePointNet(num_classes=9).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    for epoch in range(epochs_per_model):
        model.train()
        running_loss = 0.0
        
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Augmentation: Random Jitter on Spatial coordinates (Channels 0, 1, 2)
            noise = torch.randn_like(inputs[:, :3, :]) * 0.02
            inputs[:, :3, :] += noise
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
            if (i + 1) % 50 == 0:
                print(f"  -> [Epoch {epoch+1}] Batch {i+1}/{total_batches} processed...")
                
        scheduler.step()
        avg_loss = running_loss / total_batches
        print(f"=== EPOCH {epoch+1}/{epochs_per_model} COMPLETED | Average Loss: {avg_loss:.4f} ===")

    # Evaluate current model
    model.eval()
    current_model_probs = []
    
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            current_model_probs.extend(probs.cpu().numpy())
            
    ensemble_probs += np.array(current_model_probs)

# ---------------------------------------------------------
# 5. FINAL EVALUATION & REPORT
# ---------------------------------------------------------
final_preds = np.argmax(ensemble_probs, axis=1)

y_pred = final_preds + 1
y_test_original = y_test + 1

accuracy = accuracy_score(y_test_original, y_pred)
unique_codes = sorted(np.unique(y_test_original))
target_names = [species_map[code] for code in unique_codes]

report_text = classification_report(y_test_original, y_pred, target_names=target_names, zero_division=0)
print(f"\n==================================================")
print(f"FINAL POINTNET ACCURACY: {accuracy * 100:.2f}%")
print(f"==================================================\n")
print(report_text)

with open(output_accuracy, "w", encoding="utf-8") as f:
    f.write("==================================================\n")
    f.write("MULTISPECTRAL LIDAR 12-CHANNEL POINTNET CLASSIFICATION REPORT\n")
    f.write(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Architecture: Standard PointNet (8192 pts, 12 Dims) | Ensembles: {num_ensembles}\n")
    f.write("==================================================\n\n")
    f.write(f"OPTIMIZED MODEL ACCURACY: {accuracy * 100:.2f}%\n\n")
    f.write("Detailed Performance Metrics:\n")
    f.write(report_text)
    f.write("\n==================================================\n")

# ---------------------------------------------------------
# 6. PLOT PRESERVATION
# ---------------------------------------------------------
df_plot = pd.DataFrame(plot_features)
plt.figure(figsize=(10, 7))

for code, name in species_map.items():
    sub_set = df_plot[df_plot['species_code'] == code]
    if not sub_set.empty:
        plt.scatter(sub_set['Ch1_1550nm'], sub_set['Ch2_905nm'], label=name, alpha=0.7, edgecolors='none')

plt.title("3D Multispectral LiDAR Tree Species Clusters")
plt.xlabel("Channel 1 Intensity (1550 nm)")
plt.ylabel("Channel 2 Intensity (905 nm)")
plt.legend(title="Tree Species")
plt.grid(True, linestyle='--', alpha=0.5)

plt.savefig(output_plot, dpi=300)
print(f"\nReport saved to {output_accuracy}")
print(f"Plot saved to {output_plot}")
