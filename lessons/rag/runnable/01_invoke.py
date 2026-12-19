from langchain_core.runnables import RunnableLambda
import asyncio

# Синхронная функция
def add_five(x: int) -> int:
    return x+5

add_five_runnable = RunnableLambda(add_five)
print(add_five_runnable.invoke(10))

# Асинхронная функция
async def add_five_async(x: int) -> int:
    return x + 5

async_add_five_runnable = RunnableLambda(add_five_async)

print(asyncio.run(async_add_five_runnable.ainvoke(15)))