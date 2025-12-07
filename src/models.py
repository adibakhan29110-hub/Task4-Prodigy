import torch
import torchvision.models as models

def get_vgg():
    vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
    for param in vgg.parameters():
        param.requires_grad = False
    return vgg
