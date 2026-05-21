import os
import pytest
# импорт для открытия файла .env
from dotenv import load_dotenv
# DeepEvalBaseLLM - это пустой шаблон-заготовка от DeepEval
from deepeval.models.base_model import DeepEvalBaseLLM
# коннектор, через который мы отправляем запрос на сервер HuggingFace
from langchain_openai import ChatOpenAI


load_dotenv()

# Создаем кастомный класс-обертку, чтобы DeepEval принял нашу модель за судью
# по умолчанию DeepEval понимает только оригинальный OpenAI
# создаем новый класс и говорим, что теперь он официальное расширение для DeepEvalBaseLLM
class HuggingFaceRouterJudge(DeepEvalBaseLLM):
    def __init__(self):
        # настраиваем подключение к gpt-oss-120b через .env
        self.model = ChatOpenAI(
            base_url="https://router.huggingface.co/v1",
            api_key=os.getenv("HF_TOKEN"),
            model_name=os.getenv("MODEL_ID", "openai/gpt-oss-120b"),
            temperature=0.0, # Судья должен быть максимально строгим и точным
        )

    # это обязательный технический метод, который требует DeepEval
    # он просто отдает модель наружу, если фреймворку это понадобится
    def load_model(self):
        return self.model

    # когда DeepEval захочет проверить наш бот, он сам напише инструкцию и передаст ее в метод
    def generate(self, prompt: str):
        # Этот метод вызывает DeepEval под капотом, чтобы получить вердикт судьи
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str):
        # Асинхронная версия метода для сложных параллельных тестов
        response = await self.model.ainvoke(prompt)
        return response.content

    # метод для красивых отчетов
    def get_model_name(self):
        return "GPT-OSS-120B-Judge"

# создаем фикстуру, которая будет автоматически передавать Судью в любые тесты
@pytest.fixture(scope="session")
def hf_judge():
    """Фикстура инициализирует ИИ-судью один раз на всю тестовую сессию"""
    return HuggingFaceRouterJudge()
