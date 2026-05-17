from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt


MODEL_PATH = Path("models/resnet18_transfer.pt")
CLASS_NAMES_PATH = Path("models/resnet18_classes.txt")
IMAGE_PATH = Path("data/processed/images/test/river/river_0000.jpg")
OUTPUT_PATH = Path("reports/gradcam_example.png")

def load_class_names():
    if not CLASS_NAMES_PATH.exists():
        print(f"Error: class file not found: {CLASS_NAMES_PATH}")
        raise SystemExit(1)
    with open(CLASS_NAMES_PATH, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def load_model(class_names): 
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

def load_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    display_transform = transforms.Compose([transforms.Resize((224, 224))])
    
    with Image.open(image_path) as img:
        img_rgb = img.convert("RGB")
        return transform(img_rgb).unsqueeze(0), display_transform(img_rgb)

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.forward_hook = target_layer.register_forward_hook(self.save_activations)
        self.backward_hook = target_layer.register_full_backward_hook(self.save_gradients)

    def save_activations(self, module, input_data, output_data):
        self.activations = output_data.detach()

    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor, target_class_index):
        self.model.zero_grad()
        outputs = self.model(image_tensor)
        score = outputs[0, target_class_index]
        score.backward()
        
        weights = self.gradients[0].mean(dim=(1, 2))
        cam = torch.zeros(self.activations.shape[2:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * self.activations[0, i]
            
        cam = torch.relu(cam)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam.numpy()

    def close(self): 
        self.forward_hook.remove()
        self.backward_hook.remove()

def save_gradcam_visualization(display_image, cam, predicted_class, confidence):
    image_array = np.array(display_image)
    cam_resized = np.array(Image.fromarray(np.uint8(cam * 255)).resize(display_image.size)) / 255.0
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image_array)
    axes[0].set_title("Original image")
    axes[1].imshow(cam_resized, cmap="jet")
    axes[1].set_title("Grad-CAM heatmap")
    axes[2].imshow(image_array)
    axes[2].imshow(cam_resized, cmap="jet", alpha=0.45)
    axes[2].set_title(f"Pred: {predicted_class}\nConf: {confidence:.2f}")
    
    for ax in axes: ax.axis("off")
    plt.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH)
    print(f"Saved Grad-CAM visualization: {OUTPUT_PATH}")

def main(): 
    class_names = load_class_names()
    model = load_model(class_names)
    image_tensor, display_image = load_image(IMAGE_PATH)
    
    outputs = model(image_tensor)
    probs = torch.softmax(outputs, dim=1)
    confidence, predicted_idx = torch.max(probs, dim=1)
    pred_class = class_names[predicted_idx.item()]
    
    gradcam = GradCAM(model, model.layer4) 
    cam = gradcam.generate(image_tensor, predicted_idx.item())
    gradcam.close()
    
    save_gradcam_visualization(display_image, cam, pred_class, confidence.item())

if __name__ == "__main__":
    main()