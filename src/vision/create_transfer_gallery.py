from pathlib import Path
import torch
from torch import nn
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt


TEST_DIR = Path("data/processed/images/test")
MODEL_PATH = Path("models/resnet18_transfer.pt")
CLASS_NAMES_PATH = Path("models/resnet18_classes.txt")
OUTPUT_PATH = Path("reports/transfer_prediction_gallery.png")
IMAGES_PER_CLASS = 3

def load_class_names():
    if not CLASS_NAMES_PATH.exists():
        print(f"Error: class file not found: {CLASS_NAMES_PATH}")
        raise SystemExit(1)
    with open(CLASS_NAMES_PATH, "r") as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def load_model(class_names):
    model = models.resnet18(weights=None)
    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

def select_test_images(class_names):
    selected_images = []
    for class_name in class_names:
        class_dir = TEST_DIR / class_name
        image_paths = sorted([p for p in class_dir.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
        for image_path in image_paths[:IMAGES_PER_CLASS]:
            selected_images.append((image_path, class_name))
    return selected_images

def create_gallery(model, class_names):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    selected_images = select_test_images(class_names)
    rows, columns = len(class_names), IMAGES_PER_CLASS
    fig, axes = plt.subplots(rows, columns, figsize=(12, 10))
    
    for axis, (image_path, true_class) in zip(axes.flatten(), selected_images):
        with Image.open(image_path) as img:
            img_rgb = img.convert("RGB")
            img_tensor = transform(img_rgb).unsqueeze(0)
            
            with torch.no_grad():
                outputs = model(img_tensor)
                probs = torch.softmax(outputs, dim=1)
                conf, pred_idx = torch.max(probs, dim=1)
                pred_class = class_names[pred_idx.item()]
            
            axis.imshow(img_rgb)
            axis.axis("off")
            color = "green" if pred_class == true_class else "red"
            axis.set_title(f"True: {true_class}\nPred: {pred_class}\nConf: {conf.item():.2f}", color=color)

    plt.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH)
    print(f"Saved prediction gallery: {OUTPUT_PATH}")

def main():
    class_names = load_class_names()
    model = load_model(class_names)
    create_gallery(model, class_names)

if __name__ == "__main__":
    main()