import asyncio
from dotenv import load_dotenv

from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

load_dotenv()

loader = WebBaseLoader(
    "https://habr.com/ru/articles/345270/",
    verify_ssl=False
)

embeddings = OpenAIEmbeddings(
    model='openai/text-embedding-3-small',
    base_url="https://api.proxyapi.ru/v1"
)
text_splitter = SemanticChunker(embeddings)

async def load_documents():
    documents = loader.load_and_split(text_splitter=text_splitter)
    for i, document in enumerate(documents):
        print('-' * 50)
        print(f"Document {i}:")
        print(document.page_content.replace("\n", " ").strip())
        print('-' * 50)


if __name__ == "__main__":
    asyncio.run(load_documents())