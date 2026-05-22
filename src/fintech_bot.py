import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from src.schemas import FintechResponse
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "chroma_db"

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

def get_fintech_answer(query_text: str):
    """Функция, которая принимает вопрос пользователя и возвращает структурированный ответ пользователя"""
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    if len(results) == 0 or results[0][1] < 0.3:
        return FintechResponse(
            answer="К сожалению, мне не удалось найти правильную информацию в регламентах банка в ответ на ваш запрос.",
            confidence_score=0.0,
            applied_rules=[]
        )

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    formatted_prompt = prompt_template.format(context=context_text, question=query_text)

    llm = ChatOpenAI(
        base_url = "https://router.huggingface.co/v1",
        api_key = os.getenv("HF_TOKEN"),
        model_name = os.getenv("MODEL_ID", "openai/gpt-oss-120b"),
        temperature=0.0
    )

    structured_llm = llm.with_structured_output(FintechResponse)
    response = structured_llm.invoke(formatted_prompt)
    return response

if __name__ == "__main__":
    print("Тестируем нашего финтех-бота в ручном режиме...")

    test_query = "Какой максимальный лимит кэшбека по карте Platinum за месяц?"
    bot_response = get_fintech_answer(test_query)

    print("\n--- Финальный JSON-ответ от Pydantic ---")
    print(f"Ответ: {bot_response.answer}")
    print(f"Уверенность: {bot_response.confidence_score}")
    print(f"Примененные правила: {bot_response.applied_rules}")
