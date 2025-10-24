# train_cnn.py (Complete Version with Plots)
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# -------------------------
# Dataset Class
# -------------------------
class MRIDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = torch.tensor(self.images[idx], dtype=torch.float32).unsqueeze(0)  # add channel
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

# -------------------------
# Load preprocessed images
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

print(f"✅ Loaded {len(images)} images.")
print(f"Data shape: {images.shape}, Labels: {labels.shape}")

# -------------------------
# Train-test split
# -------------------------
X_train, X_val, y_train, y_val = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)

train_dataset = MRIDataset(X_train, y_train)
val_dataset = MRIDataset(X_val, y_val)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# -------------------------
# Simple CNN Model
# -------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64*16*16, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# -------------------------
# Training Setup
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# -------------------------
# Training Loop with Metrics
# -------------------------
epochs = 10
train_losses = []
val_accuracies = []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    train_losses.append(running_loss / len(train_loader))

    # Validation accuracy
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            _, preds = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (preds == y_batch).sum().item()
    val_acc = correct/total
    val_accuracies.append(val_acc)
    print(f"Epoch {epoch+1} Loss: {train_losses[-1]:.4f} | Validation Accuracy: {val_acc:.4f}")

# -------------------------
# Save trained model
# -------------------------
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/mri_cnn.pth")
print("✅ Model saved to models/mri_cnn.pth")

# -------------------------
# Plot Training Metrics
# -------------------------
os.makedirs("figures", exist_ok=True)

# Training loss
plt.figure(figsize=(6,4))
plt.plot(range(1, epochs+1), train_losses, marker='o')
plt.title("Training Loss per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.savefig("figures/training_loss.png", dpi=150)
plt.close()
print("✅ Training loss plot saved to figures/training_loss.png")

# Validation accuracy
plt.figure(figsize=(6,4))
plt.plot(range(1, epochs+1), val_accuracies, marker='o', color='green')
plt.title("Validation Accuracy per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)
plt.savefig("figures/validation_accuracy.png", dpi=150)
plt.close()
print("✅ Validation accuracy plot saved to figures/validation_accuracy.png")
