import torch
from torchvision import transforms
from PIL import Image

# 先定义设备，再将mean/std移到对应设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
std = torch.tensor([0.229, 0.224, 0.225]).to(device)

def load_image(image_path, size=512):
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.cpu(), std=std.cpu())  # 归一化用CPU上的Tensor（PIL转的Tensor默认在CPU）
    ])
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)  # 最后移到目标设备
    return image_tensor

def denormalize(tensor):
    tensor = tensor.clone()
    # 此时mean/std和tensor都在同一设备
    tensor = tensor * std.view(1, 3, 1, 1) + mean.view(1, 3, 1, 1)
    return tensor.clamp(0, 1)