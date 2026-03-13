import torch
import torch.nn as nn
import torch.optim as optim
from model import PolyCNN
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

DEVICE = torch.device("cpu")
LEARNING_RATE = 0.001
EPOCHS = 15
BATCH_SIZE = 32


train_transform = transforms.Compose([
    transforms.Resize((128, 128)),

    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),

    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

valid_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

print("loading datasets")
train_dataset = datasets.ImageFolder(root='newdata/train', transform=train_transform)
valid_dataset = datasets.ImageFolder(root='newdata/valid', transform=valid_transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Training on {len(train_dataset)} images.")
print(f"Validating on {len(valid_dataset)} images.")

model = PolyCNN(num_classes=6).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
best_valid_loss = float('inf')

#train loop
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)
    model.eval()
    valid_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in valid_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)
            valid_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        avg_valid_loss = valid_loss /len(valid_loader)
        accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] |"
        f"Train Loss: {avg_train_loss:.4f} |"
        f"Valid Loss: {avg_valid_loss:.2f} |"
        f"Valid Acc: {accuracy:.2f}%"
    )

    model_name = 'best_dice_model.pth'
    if avg_valid_loss < best_valid_loss:
        best_valid_loss =  avg_valid_loss
        torch.save(model.state_dict(), model_name)
        print(f"Model weights successfully saved to products/{model_name}!")

print("Training complete")
