"""Сервисы для предсказаний моделей."""

from src.services.predict import load_vit_model, predict_vit
from src.services.async_wrapper import predict_vit_async

__all__ = ["load_vit_model", "predict_vit", "predict_vit_async"]

