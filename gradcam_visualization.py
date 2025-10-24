# gradcam_visualization.py
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import transforms
from train_cnn import SimpleCNN  # Make sure train_cnn.py is in same folder

# -------------------------
# Settings
# -------------------------
data_dir = "data"
categories = ["no", "yes"]
sample_count = 3  # number of images per category to visualize
output_dir = "figures/gradcam"
os.makedirs(output_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Load trained model
# -------------------------
model = SimpleCNN().to(device)
model.load_state_dict(torch.load("models/mri_cnn.pth", map_location=device))
model.eval()

# -------------------------
# Hook for Grad-CAM
# -------------------------
features = None
gradients = None

def forward_hook(module, input, output):
    global features
    features = output

def backward_hook(module, grad_in, grad_out):
    global gradients
    gradients = grad_out[0]

# Register hooks on last conv layer
for name, module in model.named_modules():
    if isinstance(module, nn.Conv2d):
        last_conv = module
last_conv.register_forward_hook(forward_hook)
last_conv.register_backward_hook(backward_hook)

# -------------------------
# Process and visualize sample images
# -------------------------
transform = transforms.Compose([])  # No extra transform needed since images are normalized

for label, category in enumerate(categories):
    folder = os.path.join(data_dir, category)
    files = os.listdir(folder)[:sample_count]  # take first few images
    for i, file in enumerate(files):
        path = os.path.join(folder, file)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img_resized = cv2.resize(img, (128,128))
        img_norm = img_resized / 255.0
        input_tensor = torch.tensor(img_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        # Forward pass
        output = model(input_tensor)
        pred_class = output.argmax(dim=1).item()

        # Backward pass for Grad-CAM
        model.zero_grad()
        class_score = output[0, pred_class]
        class_score.backward()

        # Compute Grad-CAM
        pooled_gradients = torch.mean(gradients, dim=[0,2,3])
        cam = torch.zeros(features.shape[2:], dtype=torch.float32).to(device)
        for j in range(features.shape[1]):
            cam += pooled_gradients[j] * features[0,j,:,:]
        cam = cam.cpu().detach().numpy()
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (128,128))
        cam = cam - np.min(cam)
        cam = cam / np.max(cam)  # normalize 0-1
        heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = 0.6*heatmap + 0.4*np.stack([img_resized]*3, axis=-1)

        # Save the overlay
        output_path = os.path.join(output_dir, f"{category}_{i}_gradcam.png")
        cv2.imwrite(output_path, np.uint8(overlay))
        print(f"✅ Grad-CAM saved: {output_path}")

print("✅ Grad-CAM generation completed!")
