"""Сервис предсказаний для моделей классификации автомобилей."""

import time
from typing import Optional, Tuple

import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

from src.models.vit import load_vit_model as _load_vit_model, get_car_class_name
from src.utils.transforms import preprocess_for_vit

# Глобальные переменные для хранения загруженной модели
_vit_model: Optional[ViTForImageClassification] = None
_vit_feature_extractor: Optional[ViTImageProcessor] = None
_device: Optional[torch.device] = None


def load_vit_model() -> None:
    """Загружает ViT модель в память при старте приложения."""
    global _vit_model, _vit_feature_extractor, _device
    
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _vit_model, _vit_feature_extractor = _load_vit_model(device=_device)


def predict_vit(image: Image.Image) -> Tuple[str, float, float]:
    """
    Выполняет предсказание ViT для изображения.
    
    Args:
        image: PIL Image в формате RGB
        
    Returns:
        Tuple[str, float, float]: (название класса, вероятность в процентах, время в мс)
    """
    start_time = time.time()
    
    encoding = preprocess_for_vit(image, feature_extractor=_vit_feature_extractor)
    pixel_values = encoding["pixel_values"].to(_device)
    
    with torch.no_grad():
        outputs = _vit_model(pixel_values=pixel_values)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=1)[0]
        predicted_class_idx = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class_idx].item()
    
    inference_time = (time.time() - start_time) * 1000  # в миллисекундах
    class_name = get_car_class_name(predicted_class_idx)
    confidence_percent = confidence * 100
    
    return class_name, confidence_percent, inference_time

