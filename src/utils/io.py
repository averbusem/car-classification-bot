"""Функции для работы с изображениями из bytes и конвертации в PIL Image."""

from io import BytesIO

from PIL import Image


def load_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """
    Загружает изображение из bytes и конвертирует в PIL Image.

    Args:
        image_bytes: Байты изображения (например, из Telegram)

    Returns:
        PIL Image в формате RGB

    Raises:
        ValueError: Если не удалось загрузить изображение
    """
    try:
        image = Image.open(BytesIO(image_bytes))
        # Конвертируем в RGB, если изображение в другом формате (например, RGBA, L)
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image
    except Exception as e:
        raise ValueError(f"Не удалось загрузить изображение из bytes: {e}") from e


def load_image_from_path(image_path: str) -> Image.Image:
    """
    Загружает изображение из файла и конвертирует в PIL Image.

    Args:
        image_path: Путь к файлу изображения

    Returns:
        PIL Image в формате RGB

    Raises:
        FileNotFoundError: Если файл не найден
        ValueError: Если не удалось загрузить изображение
    """
    try:
        image = Image.open(image_path)
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image
    except FileNotFoundError:
        raise FileNotFoundError(f"Файл не найден: {image_path}")
    except Exception as e:
        raise ValueError(f"Не удалось загрузить изображение из {image_path}: {e}") from e

