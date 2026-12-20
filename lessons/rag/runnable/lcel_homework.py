import re, time
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from src.settings import settings


llm = init_chat_model(
    model="openai:gpt-5.2",
    api_key=settings.OPENAI_API_KEY.get_secret_value(),
    base_url=settings.PROXYAPI_BASE_URL.get_secret_value(),
    temperature=0.1
)

def clean_text(text: str) -> str:
    """Убирает лишние пробелы и переводы строк."""
    # Заменяем множественные пробелы и переводы строк на один пробел
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def calculate_stats(text: str) -> dict:
    """Считает количество слов и символов."""
    words = len(text.split())
    chars = len(text)
    return {"слов": words, "символов": chars}


sentiment_prompt = ChatPromptTemplate.from_messages([
    ("system", "Ты — эксперт по анализу тональности. Определи тональность отзыва. Ответь одним словом: Положительный, Нейтральный или Негативный."),
    ("human", "{review_text}")
])

sentiment_chain = sentiment_prompt | llm | StrOutputParser()

summary_prompt = ChatPromptTemplate.from_messages([
    ("system", "Ты - редактор. Перескажи отзыв одним предложением."),
    ("human", "{review_text}")
])
summary_chain = summary_prompt | llm | StrOutputParser()

stats_runnable = RunnableLambda(calculate_stats)


chain = (
    RunnableLambda(clean_text) | {
        "sentiment": sentiment_chain,
        "summary": summary_chain,
        "stats": stats_runnable
    }
)

def build_final_result(parallel_result: dict) -> dict:
    """Собирает финальный словарь."""
    # Если LLM-ветка упала и вернула "недоступно", можно обработать это здесь
    sentiment = parallel_result.get("sentiment", "недоступно")
    summary = parallel_result.get("summary", "недоступно")
    stats = parallel_result.get("stats", {"words": 0, "chars": 0})

    # Можно добавить дополнительную логику, например, если тональность не распознана
    if sentiment.lower() not in ["положительный", "нейтральный", "негативный"]:
        sentiment = "неопределено"

    return {
        "sentiment": sentiment,
        "summary": summary,
        "stats": stats
    }

result_builder = RunnableLambda(build_final_result)
cleaner_runnable = RunnableLambda(clean_text)


review_analyzer_chain = (
    cleaner_runnable
    | chain
    | result_builder
)

# single_review = {"review_text": "  Потрясающий товар!  Очень доволен покупкой.  "}
single_review = "  Потрясающий товар!  Очень доволен покупкой.  "

input_data = "Данный анализатор замечательный! Превосходный продукт, полностью соответствующий заявленным характеристикам. Абсолютно точно подошел под требования производства. Рекомендую! 👍"
input_data2 = "Не совсем то, о чем я думал. Вроде в карточке товара было одно, а пришло другое! Ну в целом, ок, работать с этим можно."
input_data3 = """
    ВЫ ЧТО ИЗДЕВАЕТЕСЬ!? ВЫ БЕРЕТЕ ТАКИЕ ДЕНЬГИ И ПРИСЫЛАЕТЕ ПОЛНОСТЬЮ НЕ РАБОТОСПОСОБНЫЙ ПРОДУКТ!
    ПРОШУ ВЕРНУТЬ ДЕНЬГИ ЭТО ПРОСТО НЕ ПРИЕМЛИМО! НЕ РЕКОМЕНДУЮ!
"""


print("--- Потоковый вывод для одного отзыва ---")
for chunk in review_analyzer_chain.stream(input_data2):
    print("Чанк: ", chunk)

reviews = [single_review, input_data, input_data2, input_data3]

print("--- batch по списку отзывов ---")
results = review_analyzer_chain.batch(reviews)

for i, (review, result) in enumerate(zip(reviews, results), 1):
    print(f"\n=== Отзыв {i} ===")
    print(f"Текст: {review.strip()[:60]}...")
    print(f"Тональность: {result['sentiment']}")
    print(f"Пересказ: {result['summary']}")
    print(f"Статистика: {result['stats']}")