"""Vision Transformer модель для классификации автомобилей."""

import os
from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import ViTForImageClassification, ViTImageProcessor, ViTFeatureExtractor

from src.config import settings


# Классы для классификации (соответствуют порядку в обученной модели)
CAR_CLASSES = ["Audi", "Bentley", "BMW", "Porsche", "Toyota"]

# Настройки модели по умолчанию
DEFAULT_MODEL_NAME = "google/vit-base-patch16-224"
DEFAULT_NUM_LABELS = 5


def load_vit_model(
    model_path: Optional[str] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    num_labels: int = DEFAULT_NUM_LABELS,
    device: Optional[torch.device] = None,
) -> Tuple[ViTForImageClassification, ViTImageProcessor]:
    """
    Загружает предобученную Vision Transformer модель и feature extractor.

    Args:
        model_path: Путь к файлу с весами модели (.pth). Если None, используется путь из конфига.
        model_name: Название базовой модели ViT (по умолчанию google/vit-base-patch16-224)
        num_labels: Количество классов для классификации (по умолчанию 5)
        device: Устройство для загрузки модели (CPU/GPU). Если None, определяется автоматически.

    Returns:
        Tuple[ViTForImageClassification, ViTImageProcessor]:
        - Модель ViT в режиме eval, загруженная на указанное устройство
        - ViTImageProcessor для предобработки изображений

    Raises:
        FileNotFoundError: Если файл с весами модели не найден
        RuntimeError: Если не удалось загрузить модель
    """
    # Определяем устройство
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Определяем путь к модели
    if model_path is None:
        model_path = Path(settings.VIT_MODEL_PATH)
    else:
        model_path = Path(model_path)

    # Проверяем существование файла
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Файл с весами модели не найден: {model_path}\n"
            f"Убедитесь, что модель обучена и сохранена в правильном месте."
        )

    try:
        # Загружаем базовую модель ViT
        model = ViTForImageClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            ignore_mismatched_sizes=True,  # Игнорируем несоответствие размеров, если есть
        )

        # Загружаем обученные веса
        state_dict = torch.load(model_path, map_location=device)
        
        # Обрабатываем случаи, когда state_dict может быть обернут в 'model_state_dict' или 'state_dict'
        if isinstance(state_dict, dict):
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            elif "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]

        # Загружаем веса в модель
        model.load_state_dict(state_dict, strict=False)

        # Переводим модель в режим инференса и на устройство
        model.eval()
        model.to(device)

        # Загружаем feature extractor
        try:
            feature_extractor = ViTImageProcessor.from_pretrained(model_name)
        except Exception:
            # Fallback на старый API для совместимости
            feature_extractor = ViTFeatureExtractor.from_pretrained(model_name)

        return model, feature_extractor

    except Exception as e:
        raise RuntimeError(f"Не удалось загрузить модель ViT: {e}") from e


def get_car_class_name(class_idx: int) -> str:
    """
    Возвращает название марки автомобиля по индексу класса.

    Args:
        class_idx: Индекс класса (0-4)

    Returns:
        Название марки автомобиля

    Raises:
        IndexError: Если индекс класса выходит за допустимые пределы
    """
    if not 0 <= class_idx < len(CAR_CLASSES):
        raise IndexError(
            f"Индекс класса {class_idx} выходит за пределы допустимых значений [0, {len(CAR_CLASSES) - 1}]"
        )
    return CAR_CLASSES[class_idx]

