import torch
from torchvision import transforms, models
from PIL import Image
import json

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "person_id_resnet50.pth"
CLASS_MAPPING_PATH = "person_id_class_mapping.json"

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def load_class_mapping(path=CLASS_MAPPING_PATH):
    with open(path, "r") as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    return idx_to_class

def load_model(num_classes, model_path=MODEL_PATH):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model

def infer(image_path, model, idx_to_class):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(image)
        predicted_idx = torch.argmax(outputs, dim=1).item()
    return idx_to_class[predicted_idx]
