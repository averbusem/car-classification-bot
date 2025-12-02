from aiogram import Router, types
from aiogram.filters import CommandStart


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
