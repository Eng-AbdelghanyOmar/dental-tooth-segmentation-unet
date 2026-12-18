
import cv2
import torch

from config import DEVICE
from utils import preprocess_image, postprocess_mask, create_overlay

def predict(image_path, model):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    image_tensor, original = preprocess_image(image)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():
        output = model(image_tensor)
        output = torch.sigmoid(output)
        output = (output > 0.5).float()

    mask = output.squeeze().cpu().numpy()
    mask = postprocess_mask(mask, original.shape)
    overlay = create_overlay(original, mask)

    return original, mask, overlay
