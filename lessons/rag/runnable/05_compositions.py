"""
Демонстрация композиции Runnable

Одной из ключевых возможностей интерфейса является декларативная 
композиция runnable в цепочки. Используются операторы | для 
RunnableSequence и словари для RunnableParallel.
"""

from langchain_core.runnables import RunnableLambda


# Пример 1: RunnableSequence - последовательная композиция
# print("=== RunnableSequence: Последовательная композиция ===\n")

def add_five(x: int) -> int:
    """Добавляет 5"""
    return x + 5


def multiply_by_two(x: int) -> int:
    """Умножает на 2"""
    return x * 2


def subtract_three(x: int) -> int:
    """Вычитает 3"""
    return x - 3


# # Создание последовательности с помощью оператора |
# add_runnable = RunnableLambda(add_five)
# mul_runnable = RunnableLambda(multiply_by_two)
# sub_runnable = RunnableLambda(subtract_three)

# # Компонуем: (x + 5) * 2 - 3
# sequence = add_runnable | mul_runnable | sub_runnable


# # Тестирование
# input_value = 3
# result = sequence.invoke(input_value)
# print(f"Входные данные: {input_value}")
# print(f"(10 + 5) * 2 - 3 = {result}")
# print(f"Проверка: ({input_value} + 5) * 2 = {(input_value+5)*2} - 3 = {(input_value+5)*2-3}\n")

# # Batch для последовательности
# print("Batch для последовательности:")
# inputs = [1, 2, 3, 4, 5]
# results = sequence.batch(inputs)
# print(f"Входы: {inputs}")
# print(f"Результаты: {results}\n")


# Пример 2: RunnableParallel - параллельная композиция
# print("=== RunnableParallel: Параллельная композиция ===\n")

# def square(x: int) -> int:
#     """Возводит в квадрат"""
#     return x ** 2


# def cube(x: int) -> int:
#     """Возводит в куб"""
#     return x ** 3


# def double(x: int) -> int:
#     """Удваивает"""
#     return x * 2


# # Создание параллельной композиции используя словарь
# parallel = RunnableLambda(lambda x: x) | {
#     "squared": RunnableLambda(square),
#     "cubed": RunnableLambda(cube),
#     "doubled": RunnableLambda(double)
# }

# input_data = 4

# result = parallel.invoke(input_data)
# print(f"Входные данные: {input_data}")
# print(f"Результат параллельной обработки:")
# for key, value in result.items():
#     print(f"  {key}: {value}")

# print("\nBatch для параллельной композиции:")
# inputs = [5, 3, 4]
# results = parallel.batch(inputs)

# """
# [
#    {'squared': 25, 'cubed': 125, 'doubled': 10},
#    {'squared': 9, 'cubed': 27, 'doubled': 6},
#    {'squared': 16, 'cubed': 64, 'doubled': 8}
# ]
# """


# print(results)
# for i, result in enumerate(results):
#     print(f"Входное значение {inputs[i]}: {result}\n")


# # Пример 3: Смешанная композиция (последовательность + параллель)
# print("=== Смешанная композиция ===\n")

# # Сначала обрабатываем данные, потом распределяем на параллельные ветви
# def prepare_data(x: int) -> int:
#     """Подготавливает данные"""
#     return x + 10


# # Последовательность: подготовка -> параллельная обработка
# mixed = RunnableLambda(prepare_data) | {
#     "result_a": RunnableLambda(lambda x: x * 2),
#     "result_b": RunnableLambda(lambda x: x + 100),
#     "result_c": RunnableLambda(lambda x: x ** 2)
# }

# result = mixed.invoke(5)
# print(f"Входные данные: 5")
# print(f"Подготовка: 5 + 10 = 15")
# print(f"Параллельная обработка 15:")
# for key, value in result.items():
#     print(f"  {key}: {value}\n")


# """
# Входные данные: 5
# Подготовка: 5 + 10 = 15
# Параллельная обработка 15:
#   result_a: 30
#   result_b: 115
#   result_c: 225
# """

# # Пример 4: Использование метода pipe()
# print("=== Использование метода pipe() ===\n")

# runnable_a = RunnableLambda(add_five)
# runnable_b = RunnableLambda(multiply_by_two)
# runnable_c = RunnableLambda(subtract_three)

# # Явное использование pipe
# pipe_sequence = runnable_a.pipe(runnable_b, runnable_c)

# result = pipe_sequence.invoke(10)
# print(f"Результат с pipe: {result}")
# print(f"Эквивалентно: runnable_a | runnable_b | runnable_c\n")

# """
# Результат с pipe: 27

# """

# # Пример 5: Сложная композиция с преобразованием типов
# print("=== Сложная композиция с преобразованием типов ===\n")

def string_to_list(s: str) -> list:
    """Преобразует строку в список слов"""
    return s.split()


def count_items(items: list) -> int:
    """Считает количество элементов"""
    return len(items)


def multiply_result(x: int) -> str:
    """Умножает на 10 и преобразует в строку"""
    return f"Result: {x * 10}"


# complex_chain = (
#     RunnableLambda(string_to_list) | 
#     RunnableLambda(count_items) | 
#     RunnableLambda(multiply_result)
# )

# input_data = "Жизнь как детская рубашка"
# input_words_list = string_to_list(input_data)

# result = complex_chain.invoke(input_data)
# print(f"Входная строка: '{input_data}'")
# # print(f"1. Разбиваем на слова: ['{input_words_list[0]}', '{input_words_list[1]}', '{input_words_list[2]}']")
# print(f"1. Разбиваем на слова: ['{", ".join(word for word in input_words_list)}']")
# print(f"2. Считаем элементы: {count_items(input_words_list)}")
# print(f"3. Умножаем на 10 и преобразуем: {result}\n")


# # Пример 6: Работа с batch для составных цепочек
print("=== Batch для составных цепочек ===\n")

texts = ["Lang Chain Epic Course", "Python Code", "AI Runnable"]
text_chain = (
    RunnableLambda(string_to_list) | 
    RunnableLambda(count_items)
)

results = text_chain.batch(texts)
for text, count in zip(texts, results):
    print(f"'{text}' -> {count}") 