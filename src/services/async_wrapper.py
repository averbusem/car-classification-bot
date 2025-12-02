"""Асинхронный wrapper для выполнения предсказаний в executor."""

import asyncio
from typing import Tuple

from PIL import Image

from src.services.predict import predict_vit


async def predict_vit_async(image: Image.Image) -> Tuple[str, float, float]:
    """
    Асинхронный wrapper для predict_vit.
    Выполняет предсказание в отдельном потоке, не блокируя event loop.
    
    Args:
        image: PIL Image в формате RGB
        
    Returns:
        Tuple[str, float, float]: (название класса, вероятность в процентах, время в мс)
    """
    return await asyncio.to_thread(predict_vit, image)

