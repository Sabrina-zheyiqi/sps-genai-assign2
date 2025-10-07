import torch
from fastapi import FastAPI, UploadFile, File
from torchvision import transforms
from PIL import Image
from model import CNNClassifier

app = FastAPI()
model = CNNClassifier()
model.load_state_dict(torch.load("cnn_cifar10.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
])

classes = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

@app.post("/api/v1/classify")
async def classify_image(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")
    x = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(x)
        pred = torch.argmax(outputs, 1).item()
    return {"predicted_class": classes[pred]}
