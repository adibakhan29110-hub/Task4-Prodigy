import torch
import torch.optim as optim
import torch.nn as nn
from models import get_vgg
from utils import load_image, save_image
from PIL import Image
import torchvision.transforms as transforms
import os  # For path handling

CONTENT_LAYERS = ['21']  # VGG19 relu4_2
STYLE_LAYERS = ['0', '5', '10', '19', '28']  # VGG19 style layers

def gram_matrix(tensor):
    b, c, h, w = tensor.size()
    features = tensor.view(c, h * w)
    G = torch.mm(features, features.t())
    return G / (c * h * w)

def extract_features(x, model):
    features = {}
    for name, layer in model._modules.items():
        x = layer(x)
        if name in CONTENT_LAYERS + STYLE_LAYERS:
            features[name] = x
    return features

def run_style_transfer(content_path, style_path, output_path, steps=300, style_weight=1e6, content_weight=1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on:", device)

    vgg = get_vgg().to(device).eval()

    # Load images
    content = load_image(content_path).to(device)
    style = load_image(style_path).to(device)

    target = content.clone().requires_grad_(True)

    content_features = extract_features(content, vgg)
    style_features = extract_features(style, vgg)
    style_grams = {ly: gram_matrix(style_features[ly]) for ly in STYLE_LAYERS}

    optimizer = optim.Adam([target], lr=0.01)

    for step in range(1, steps + 1):
        target_features = extract_features(target, vgg)

        # Content loss
        content_loss = nn.functional.mse_loss(
            target_features[CONTENT_LAYERS[0]],
            content_features[CONTENT_LAYERS[0]]
        )

        # Style loss
        style_loss = 0
        for ly in STYLE_LAYERS:
            tgt_f = target_features[ly]
            tgt_g = gram_matrix(tgt_f)
            style_g = style_grams[ly]
            style_loss += nn.functional.mse_loss(tgt_g, style_g)

        loss = content_weight * content_loss + style_weight * style_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Print every step
        print(f"Step {step}/{steps}, Loss: {loss.item():.4f}")

    # Save image
    save_image(target, output_path)
    print("Saved:", output_path)

    # Show image
    to_pil = transforms.ToPILImage()
    img = target.clone().detach().cpu()
    img = to_pil(img.squeeze(0))  # remove batch dimension
    img.show()


if __name__ == "__main__":
    # Get the folder where the script is located
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Paths relative to script
    content_path = os.path.join(base_dir, "content.jpg")
    style_path = os.path.join(base_dir, "style.png")  # <-- change here
    output_path = os.path.join(base_dir, "output.jpg")

    # Run style transfer
    run_style_transfer(content_path, style_path, output_path, steps=300)
