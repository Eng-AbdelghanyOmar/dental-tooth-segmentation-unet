
import cv2
import numpy as np
import torch

from config import IMAGE_SIZE

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

def preprocess_image(image):
    original = image.copy()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = image.astype(np.float32) / 255.0
    image = (image - MEAN) / STD
    image = image.transpose(2, 0, 1)
    image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
    return image, original

def postprocess_mask(mask, original_shape):
    mask = cv2.resize(mask, (original_shape[1], original_shape[0]))
    mask = (mask > 0.5).astype(np.uint8)
    return mask

def create_overlay(original, mask):
    overlay = original.copy()
    overlay[mask == 1] = [0, 255, 0]
    return overlay
