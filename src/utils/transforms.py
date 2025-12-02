"""Преобразования изображений для моделей машинного обучения."""

from typing import Dict, Optional

import torch
from PIL import Image
from transformers import ViTFeatureExtractor, ViTImageProcessor


def get_vit_feature_extractor(model_name: str = "google/vit-base-patch16-224") -> ViTImageProcessor:
    """
    Создает и возвращает ViT Feature Extractor для предобработки изображений.

    Args:
        model_name: Название модели ViT (по умолчанию google/vit-base-patch16-224)

    Returns:
        ViTImageProcessor для предобработки изображений
    """
    # В новых версиях transformers используется ViTImageProcessor вместо ViTFeatureExtractor
    try:
        return ViTImageProcessor.from_pretrained(model_name)
    except Exception:
        # Fallback на старый API для совместимости
        return ViTFeatureExtractor.from_pretrained(model_name)


def preprocess_for_vit(
    image: Image.Image,
    feature_extractor: Optional[ViTImageProcessor] = None,
    model_name: str = "google/vit-base-patch16-224",
) -> Dict[str, torch.Tensor]:
    """
    Предобрабатывает изображение для Vision Transformer.

    Выполняет:
    - Resize до 224x224
    - Нормализацию
    - Конвертацию в тензор

    Args:
        image: PIL Image в формате RGB
        feature_extractor: Предзагруженный ViTImageProcessor (опционально)
        model_name: Название модели ViT (используется, если feature_extractor не передан)

    Returns:
        Словарь с ключом 'pixel_values' и тензором изображения
        Формат: {'pixel_values': torch.Tensor} где тензор имеет форму (1, 3, 224, 224)
    """
    if feature_extractor is None:
        feature_extractor = get_vit_feature_extractor(model_name)

    # Feature extractor автоматически применяет resize, normalize и конвертацию в тензор
    encoding = feature_extractor(image, return_tensors="pt")
    return encoding

