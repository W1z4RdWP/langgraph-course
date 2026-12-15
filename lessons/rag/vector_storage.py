from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document

from src.settings import settings


# Инициализация модели
embeddings_model = OpenAIEmbeddings(
	api_key=settings.OPENAI_API_KEY.get_secret_value(),
    model="openai/text-embedding-3-small",
	base_url=settings.PROXYAPI_BASE_URL.get_secret_value(),
)
vector_store = InMemoryVectorStore(embedding=embeddings_model)

query = "Python программирование"

print("=" * 60)
print("ПАРАМЕТРЫ ПОИСКА (similarity_search)")
print("=" * 60)


doc_1 = Document(
	page_content="lalalallaa",
	metadata={"source": "tv"}
)

doc_2 = Document(
	page_content="Nanananana",
	metadata={"source":"news"}
)

doc_3 = Document(
	page_content="Breaking NEWS!",
	metadata={"source":"SM"}
)

documents = [doc_1, doc_2, doc_3]

vector_store.add_documents(documents=documents, ids=['doc1','doc2','doc3'])

print(f"\n📃 Запрос: '{query}'\n")

for k_val in [1,3,5]:
    results = vector_store.similarity_search(query, k=k_val)
    print(f"\n{'-'*60}")
    print(f"Результаты с k={k_val} (количество результатов): ")
    print(f"{'-'*60}")
    print(f"Найдено результатов: {len(results)}")
    for i,doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content}")


print(f"\n{'=' * 60}")
print("ОСНОВНЫЕ ПАРАМЕТРЫ:")
print("=" * 60)
