from langchain_core.runnables import RunnableLambda, RunnableSequence

# Шаг 1: умножаем на 2
runnable1 = RunnableLambda(lambda x: x * 2)

# Шаг 2: прибавляем 1
runnable2 = RunnableLambda(lambda x: x + 1)

# Шаг 3: превращаем в строку
runnable3 = RunnableLambda(lambda x: f"Результат: {x}")

# Собираем последовательность
chain = RunnableSequence(runnable1, runnable2, runnable3)

# Запускаем
print(chain.invoke(5)) 
# 1) runnable1(5) -> 10
# 2) runnable2(10) -> 11
# 3) runnable3(11) -> "Результат: 11"