# mri_preprocessing.py (Fully Updated)
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# -------------------------
# Settings
# -------------------------
data_dir = "data"
categories = ["no", "yes"]  # 0 = No Tumor, 1 = Tumor
output_dir = "figures"
os.makedirs(output_dir, exist_ok=True)

# -------------------------
# Load and preprocess images
# -------------------------
images = []
labels = []

for label, category in enumerate(categories):
    folder = os.path.join(data_dir, category)
    for file in tqdm(os.listdir(folder), desc=f"Loading {category} images"):
        path = os.path.join(folder, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (128, 128))
        img = img / 255.0  # normalize
        images.append(img)
        labels.append(label)

images = np.array(images)
labels = np.array(labels)

print(f"✅ Loaded {len(images)} images.")
print(f"Data shape: {images.shape}, Labels: {labels.shape}")

# -------------------------
# Plot sample images grid
# -------------------------
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(images[i], cmap='gray')
    ax.set_title(f"Label: {'Tumor' if labels[i] else 'No Tumor'}")
    ax.axis("off")
plt.tight_layout()
sample_plot_path = os.path.join(output_dir, "sample_mri_images.png")
plt.savefig(sample_plot_path, dpi=150)  # Save before closing
plt.close(fig)
print(f"✅ Sample image grid saved to {sample_plot_path}")

# -------------------------
# Plot pixel intensity distribution
# -------------------------
fig2 = plt.figure(figsize=(6, 4))
sns.histplot(images.ravel(), bins=50, kde=True)
plt.title("Pixel Intensity Distribution")
plt.xlabel("Intensity")
plt.ylabel("Frequency")
intensity_plot_path = os.path.join(output_dir, "pixel_intensity_distribution.png")
plt.savefig(intensity_plot_path, dpi=150)
plt.close(fig2)
print(f"✅ Pixel intensity plot saved to {intensity_plot_path}")
