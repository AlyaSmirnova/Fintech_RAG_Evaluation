# пишем здесь сам ИИ-чат-бот, куда пользователи будут писать свои вопросы
# этот чат-бот принимает вопрос пользователя, идет в chroma_db, ищет там релевантные чанки,
# упаковывает их в Pydantic-схему и отдает структурированный JSON-ответ с помощью модели gpt-oss-120b

import os
# импортируем класс БД, чтобы программа могла открыть нашу БД
from langchain_chroma import Chroma
# переводчик нам снова нужен, чтобы перевести вопрос клиента
from langchain_huggingface import HuggingFaceEmbeddings
# класс-коннектор LangChain; с его помощью настраиваем связь с Hugging Face Router через привычный стандарт OpenAI API
from langchain_openai import ChatOpenAI
# инструмент для сборки промптов: чтобы красиво объединить системные иснтрукции, контекст и вопрос пользователя
from langchain_core.prompts import ChatPromptTemplate
from src.schemas import FintechResponse
from dotenv import load_dotenv

load_dotenv()

# Путь к нашей векторной БД
CHROMA_PATH = "chroma_db"

# Строгие инструкции к ИИ-модели
PROMPT_TEMPLATE = """
Ты - профессиональный ИИ-ассистент в Future Bank. 
Ответь на вопрос клиента, основываясь ТОЛЬКО на предоставленном официальном контексте банка. 
Если в контексте нет ответа на вопрос, честно напиши, что ты не знаешь ответа. Не придумывай факты.

---
Официальный контекст банка: {context}
---

Вопрос клиента: {question}

Сформируй ответ строго в формате требуемой JSON-схемы.
"""

# на вход функция получает вопрос пользователя банка
def get_fintech_answer(query_text: str):
    """Функция, которая принимает вопрос пользователя и возвращает структурированный ответ пользователя"""
    # 1. Подлкючаем модель для перевода вопроса пользователя в векторы
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
    # 2. Подключаемся к нашей готовой БД, передаем ей нашу модель-переводчик (embeddings)
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    # 3. Ищем в нашей БД 3 самых похожих по смыслу с вопросом чанка
    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    # 4. Проверка безопасности: если совпадений не будет или ниже 30% (0.3) - бот тогда не должен отвечать
    if len(results) == 0 or results[0][1] < 0.3:
        return FintechResponse(
            answer="К сожалению, мне не удалось найти правильную информацию в регламентах банка в ответ на ваш запрос.",
            confidence_score=0.0,
            applied_rules=[]
        )

    # 5. Склеиваем тексты найденных 3-х кусочков в один большой контекст для ИИ
    # это цикл: он берет текст из каждого из 3-х кусков и склеивает их в одну большую текстовую строку, разделяя дефисами ---
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])

    # 6. Создаем умный шаблон LangChain и заполняем его данными
    # prompt_template - превращаем нашу текстовую инструкцию в умный объект LangChain
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    # заполнение бланка: склеенный кусок вставляется в {context}, вопрос - в {question}
    formatted_prompt = prompt_template.format(context=context_text, question=query_text)

    # 7. Настраиваем подключение к нашей основной модели gpt-oss-120b через Hugging Face Router
    llm = ChatOpenAI(
        base_url = "https://router.huggingface.co/v1",
        api_key = os.getenv("HF_TOKEN"),
        model_name = os.getenv("MODEL_ID", "openai/gpt-oss-120b"),
        temperature=0.0  # чтобы ИИ отвечал строго по фактам
    )

    # 8. Связываем модель ИИ с нашей Pydantic-схемой из файла schemas.py
    # метод with_structured_output() - принудительно заставляет ИИ-модель отбросить привычный разговорный стиль
    # и сгенерировать ответ в виде строгого JSON-объекта, ориентируясь на структуру нашей Pydantic-схемы FintechResponse
    structured_llm = llm.with_structured_output(FintechResponse)

    # 9. Отправляем промпт в ИИ и получаем строго структурированный JSON-объект
    response = structured_llm.invoke(formatted_prompt)

    return response

if __name__ == "__main__":
    print("Тестируем нашего финтех-бота в ручном режиме...")

    # Тестовый вопрос на русском языке
    test_query = "Какой максимальный лимит кэшбека по карте Platinum за месяц?"

    # Запускаем бота
    bot_response = get_fintech_answer(test_query)

    print("\n--- Финальный JSON-ответ от Pydantic ---")
    print(f"Ответ: {bot_response.answer}")
    print(f"Уверенность: {bot_response.confidence_score}")
    print(f"Примененные правила: {bot_response.applied_rules}")
