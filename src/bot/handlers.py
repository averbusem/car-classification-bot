from aiogram import Router, types
from aiogram.enums import ContentType
from aiogram.filters import CommandStart

from src.services.async_wrapper import predict_vit_async
from src.utils.io import load_image_from_bytes


router = Router()


@router.message(CommandStart())
async def start_cmd(
    message: types.Message,
):
    return await message.answer(
        "Привет! 👋\n\n"
        "Я могу распознать одну из 5 марок автомобилей: Audi, Bentley, BMW, Porsche, Toyota.\n\n"
        "Пришлите фотографию автомобиля, и я дам прогноз от двух нейросетей"
    )


@router.message(lambda message: message.content_type == ContentType.PHOTO)
async def handle_photo(message: types.Message):
    photo = message.photo[-1]
    
    file = await message.bot.download(photo)
    image_bytes = file.read()
    image = load_image_from_bytes(image_bytes)
    
    brand, confidence, inference_time = await predict_vit_async(image)
    
    response = (
        "📊 Результаты распознавания:\n\n"
        f"🤖 Vision Transformer:\n"
        f"   Марка: {brand}\n"
        f"   Вероятность: {confidence:.0f}%\n"
        f"   Время обработки: {inference_time:.0f} ms\n\n"
        "📩 Присылайте новые фото, и я дам прогноз."
    )
    
    await message.answer(response)
