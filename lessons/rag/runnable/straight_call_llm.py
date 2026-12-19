from langchain.chat_models import init_chat_model
from src.settings import settings

model = init_chat_model(
    model="openai:gpt-5.2",
    api_key=settings.OPENAI_API_KEY.get_secret_value(),
    base_url=settings.PROXYAPI_BASE_URL.get_secret_value(),
    temperature=0.1
)
response = model.invoke("Почему попугаи говорят???")
print(response.content)
