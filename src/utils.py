from PIL import Image
import torchvision.transforms as transforms
import torch

def load_image(path, max_size=512):
    img = Image.open(path).convert("RGB")

    size = max(img.size)
    if size > max_size:
        scale = max_size / size
        new_w = int(img.width * scale)
        new_h = int(img.height * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    transform = transforms.ToTensor()
    img = transform(img).unsqueeze(0)
    return img

def save_image(tensor, path):
    img = tensor.clone().detach().cpu().squeeze()
    img = transforms.ToPILImage()(img)
    img.save(path)
