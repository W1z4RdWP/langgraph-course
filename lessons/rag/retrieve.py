from langchain_core.documents import Document
from langgraph.graph import MessagesState
from langgraph.graph import START, END, StateGraph
from typing import TypedDict

facts = [
    "Зир’фан из туманности Орфелия",
    "Полупрозрачное тело с биолюминесцентными жилами, меняющими цвет по эмоциям",
    "Общается через резонансные колебания костей черепа собеседника, без звуков",
    "Питается звездным ветром, фильтруя заряженные частицы через хитиновый гребень на спине",
    "Время воспринимает нелинейно и помнит будущие «эхо-варианты», избегая опасностей заранее"
]


def retrieve(state: MessagesState):
    docs = [Document(page_content=fact, metadata={"animal": "Zir'fan"}) for fact in facts]
    return {"context": "\n".join([doc.page_content for doc in docs])}

# Демонстрационный граф
builder = StateGraph(MessagesState)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", retrieve)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

rag_agent_graph = builder.compile()