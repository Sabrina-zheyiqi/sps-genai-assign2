import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from model import CNNClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 10
LR = 1e-3
BATCH_SIZE = 128

def get_loaders():
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    train = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
    test = datasets.CIFAR10('./data', train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader

def train():
    train_loader, test_loader = get_loaders()
    model = CNNClassifier().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), "cnn_cifar10.pth")
    print("Model saved!")

if __name__ == "__main__":
    train()
