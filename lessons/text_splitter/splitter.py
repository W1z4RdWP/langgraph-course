import pprint, os
from langchain_text_splitters import RecursiveCharacterTextSplitter


text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=100)

# Получаем путь к папке, где лежит splitter.py
base_dir = os.path.dirname(os.path.abspath(__file__))

# Склеиваем путь к папке скрипта и имя файла
file_path = os.path.join(base_dir, 'some_text')

with open(file_path, 'r') as f:
    document = f.read()

texts = text_splitter.split_text(document)
# pprint.pprint(texts)

docs = text_splitter.create_documents([document])
pprint.pprint(docs)
print("Кусков текста: ", len(docs))
