import base64
import requests
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage
from src.settings import settings


def get_direct_video_url_from_yandex(share_link: str) -> str:
    """Получает прямую ссылку на видеофайл по публичной ссылке Яндекс.Диска"""
    api_url = "https://cloud-api.yandex.net/v1/disk/public/resources"
    response = requests.get(api_url, params={"public_key": share_link})
    response.raise_for_status()
    data = response.json()
    # Проверяем, что это видео
    if data.get("type") != "file" or not data.get("file"):
        raise ValueError("Ссылка ведёт не на файл или файл недоступен")
    return data["file"]  # прямая ссылка на скачивание


if __name__ == "__main__":
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        base_url='https://api.proxyapi.ru/google',
        api_key=settings.OPENAI_API_KEY
    )

    # Ссылка на видео на Яндекс.Диске (должна быть опубликована)
    yandex_video_url = "https://disk.yandex.ru/i/UfrITs4SOH-m-Q"

    # Получаем прямую ссылку на файл
    direct_url = get_direct_video_url_from_yandex(yandex_video_url)

    recognize_msg = HumanMessage(content=[
        {"type": "text", "text": "Что происходит на этом видео?"},
        {
            "type": "video_url",  # тип для Gemini
            "video_url": direct_url  # прямая ссылка на видео
        }
    ])

    result = model.invoke([recognize_msg])
    with open("output.md", "w", encoding="utf-8") as md_file:
        md_file.write(result.content)