# Multimedia video example
import base64
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.settings import settings

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-pro-preview",
    base_url="https://api.proxyapi.ru/google",
    api_key=settings.GEMINI_API_KEY.get_secret_value(),
)


def extract_text(content) -> str:
    """Достаёт только текстовые блоки из content (str или list[dict])."""
    if isinstance(content, str):
        return content.strip()

    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and item.get("text"):
                    parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)

    return "\n\n".join(parts).strip()


def save_markdown(text: str, video_path: Path, output_path: Path) -> Path:
    md = (
        f"# Описание видео\n\n"
        f"- **Файл:** `{video_path.name}`\n"
        f"- **Модель:** `gemini-3.1-pro-preview`\n"
        f"- **Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        f"---\n\n"
        f"{text}\n"
    )
    output_path.write_text(md, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    current_file = Path(__file__).resolve()
    video_path = current_file.parent.parent / "resources" / "video.mkv"
    output_path = current_file.parent / "video_summary.md"

    with open(video_path, "rb") as f:
        video_data = base64.standard_b64encode(f.read()).decode("utf-8")

    recognize_message = HumanMessage(content=[
        {"type": "text", "text": "Опишите содержимое этого видео."},
        {
            "type": "video",
            "base64": video_data,
            "mime_type": "video/mp4",
        },
    ])

    result = model.invoke([recognize_message])
    text = extract_text(result.content)

    if not text:
        raise RuntimeError("Модель не вернула текст")

    saved = save_markdown(text, video_path, output_path)
    print(f"Готово. Markdown сохранён: {saved}")