# Multimedia video example (chunked)
import base64
import time
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from rich.console import Console
from rich.progress import (
    BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn,
)

# MoviePy 2.x / 1.x совместимость
try:
    from moviepy import VideoFileClip
except ImportError:
    from moviepy.editor import VideoFileClip

from src.settings import settings

console = Console()

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-pro-preview",
    base_url="https://api.proxyapi.ru/google",
    api_key=settings.GEMINI_API_KEY.get_secret_value(),
)

# --- Настройки ---
CHUNK_SECONDS = 120        # длина одного фрагмента
GROUP_SIZE = 3             # фрагментов в одной «пачке» batch
GROUP_DELAY = 20           # пауза между пачками (секунды)
CHUNK_BITRATE = "1000k"    # ~15 МБ на 120 с — влезает в inline-лимит 20 МБ


# ---------- Утилиты ----------
def extract_text(content) -> str:
    if isinstance(content, str):
        return content.strip()
    parts = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
    return "\n\n".join(parts).strip()


def _subclip(clip, start, end):
    """Совместимость MoviePy 1.x / 2.x."""
    if hasattr(clip, "subclipped"):
        return clip.subclipped(start, end)
    return clip.subclip(start, end)


# ---------- 1. Нарезка видео ----------
def split_video(video_path: Path, chunk_dir: Path, seconds: int) -> list[Path]:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[Path] = []

    with VideoFileClip(str(video_path)) as clip:
        duration = clip.duration
        total = int(duration // seconds) + (1 if duration % seconds else 0)
        console.print(
            f"[cyan]Длительность: {duration:.1f} с → фрагментов: {total} "
            f"по {seconds} с[/cyan]"
        )

        for i in range(total):
            start = i * seconds
            end = min(start + seconds, duration)
            chunk_path = chunk_dir / f"chunk_{i:03d}.mp4"

            if chunk_path.exists():
                console.print(f"[dim]chunk_{i:03d}.mp4 уже есть, пропускаю[/dim]")
            else:
                sub = _subclip(clip, start, end)
                sub.write_videofile(
                    str(chunk_path),
                    codec="libx264",
                    audio_codec="aac",
                    bitrate=CHUNK_BITRATE,   # контролируем размер
                    preset="fast",
                    logger=None,             # тишина в консоли
                )
            chunks.append(chunk_path)

    return chunks


# ---------- 2. Анализ одного фрагмента ----------
def encode_chunk(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def make_analyzer(total_chunks: int) -> RunnableLambda:
    """Возвращает Runnable, принимающий (index, path) → строка описания."""

    def _analyze(item):
        idx, path = item
        video_data = encode_chunk(path)
        message = HumanMessage(content=[
            {
                "type": "text",
                "text": (
                    f"Опиши содержимое этого фрагмента видео "
                    f"(фрагмент {idx + 1} из {total_chunks}). "
                    "Кратко, но информативно: что происходит, кто говорит, "
                    "какие ключевые моменты."
                ),
            },
            {"type": "video", "base64": video_data, "mime_type": "video/mp4"},
        ])
        result = model.invoke([message])
        return extract_text(result.content)

    return RunnableLambda(_analyze)


# ---------- 3. Склейка описаний через LLM ----------
combine_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Ты — редактор. На основе описаний последовательных фрагментов одного "
        "видео составь единый связный пересказ всего видео. Убери повторы, "
        "восстанови логическую последовательность, сохрани ключевые детали. "
        "Пиши по-русски, структурируй заголовками и списками.",
    ),
    ("human", "{joined}"),
])
combine_chain = combine_prompt | model | StrOutputParser()


def combine_descriptions(descriptions: list[str]) -> str:
    joined = "\n\n".join(
        f"### Фрагмент {i + 1}\n{d}" for i, d in enumerate(descriptions)
    )
    return combine_chain.invoke({"joined": joined})


# ---------- 4. Сохранение ----------
def save_markdown(text: str, video_path: Path, output_path: Path,
                  chunks_count: int) -> Path:
    md = (
        f"# Описание видео\n\n"
        f"- **Файл:** `{video_path.name}`\n"
        f"- **Модель:** `gemini-3.1-pro-preview`\n"
        f"- **Фрагментов:** {chunks_count} по {CHUNK_SECONDS} с\n"
        f"- **Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        f"---\n\n"
        f"{text}\n"
    )
    output_path.write_text(md, encoding="utf-8")
    return output_path


# ---------- main ----------
if __name__ == "__main__":
    current_file = Path(__file__).resolve()
    video_path = current_file.parent.parent / "resources" / "sobes4.mp4"
    chunk_dir = current_file.parent / "chunks"
    output_path = current_file.parent / "video_summary.md"

    # 1. Нарезка
    chunks = split_video(video_path, chunk_dir, CHUNK_SECONDS)
    total = len(chunks)

    # 2. Анализ группами через batch
    analyzer = make_analyzer(total)
    items = list(enumerate(chunks))
    descriptions: list[str] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Анализирую фрагменты…", total=total)

        for start in range(0, total, GROUP_SIZE):
            group = items[start:start + GROUP_SIZE]

            progress.update(
                task,
                description=f"Пачка {start // GROUP_SIZE + 1}: "
                            f"фрагменты {start + 1}–{start + len(group)}",
            )

            try:
                group_results = analyzer.batch(group)
            except Exception as e:
                console.print(f"[red]Пачка упала: {e}. Пробую по одному…[/red]")
                group_results = []
                for it in group:
                    try:
                        group_results.append(analyzer.invoke(it))
                    except Exception as e2:
                        console.print(f"[red]Фрагмент {it[0]+1} не удался: {e2}[/red]")
                        group_results.append("недоступно")

            descriptions.extend(group_results)
            progress.advance(task, len(group))

            # Пауза перед следующей пачкой
            if start + GROUP_SIZE < total:
                progress.update(
                    task,
                    description=f"Пауза {GROUP_DELAY} с (лимиты API)…",
                )
                time.sleep(GROUP_DELAY)

    # 3. Склейка
    console.print("[cyan]Собираю единый пересказ через LLM…[/cyan]")
    final_text = combine_descriptions(descriptions)

    # 4. Сохранение
    saved = save_markdown(final_text, video_path, output_path, total)
    console.print(f"[green]Готово.[/green] Markdown сохранён: {saved}")