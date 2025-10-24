# evaluate_cnn.py
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import Dataset, DataLoader
from train_cnn import SimpleCNN  # Import the CNN class

# -------------------------
# Dataset class
# -------------------------
class MRIDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = torch.tensor(self.images[idx], dtype=torch.float32).unsqueeze(0)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

# -------------------------
# Load images and labels
# -------------------------
data_dir = "data"
categories = ["no", "yes"]

images = []
labels = []

for label, category in enumerate(categories):
    folder = os.path.join(data_dir, category)
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (128, 128))
        img = img / 255.0
        images.append(img)
        labels.append(label)

images = np.array(images)
labels = np.array(labels)

# -------------------------
# Train-validation split (same as training)
# -------------------------
from sklearn.model_selection import train_test_split
_, X_val, _, y_val = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)

val_dataset = MRIDataset(X_val, y_val)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# -------------------------
# Load trained model
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN().to(device)
model.load_state_dict(torch.load("models/mri_cnn.pth", map_location=device))
model.eval()

# -------------------------
# Collect predictions
# -------------------------
all_preds = []
all_labels = []

with torch.no_grad():
    for X_batch, y_batch in val_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        outputs = model(X_batch)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())

# -------------------------
# Compute metrics
# -------------------------
acc = accuracy_score(all_labels, all_preds)
prec = precision_score(all_labels, all_preds)
rec = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)

metrics = {
    "Accuracy": [acc],
    "Precision": [prec],
    "Recall": [rec],
    "F1-score": [f1]
}

df = pd.DataFrame(metrics)
os.makedirs("results", exist_ok=True)
df.to_csv("results/validation_metrics.csv", index=False)

print("✅ Metrics computed and saved to results/validation_metrics.csv")
print(df)
