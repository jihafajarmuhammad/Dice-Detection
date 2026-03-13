import torch
from torchvision import transforms
from PIL import Image
from model import PolyCNN

device = torch.device("cpu")
model = PolyCNN(num_classes=6).to(device)
model.load_state_dict(torch.load('best_dice_model.pth'))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
class_names = ['d10', 'd12', 'd20', 'd4', 'd6', 'd8']

def predict_image(image_path):
    try:
        image = Image.open(image_path).convert('RGB')
    except FileNotFoundError:
        print(f"Error: Could not find the image at {image_path}")
        return

    input_tensor = transform(image)
    input_batch = input_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_batch)
        _, predicted_index = torch.max(output, 1)
        predicted_class = class_names[predicted_index.item()]
        print(f"Prediction for {image_path}: {predicted_class}")

test_image_path = 'data/d4/d4_angle_color004.jpg'
predict_image(test_image_path)