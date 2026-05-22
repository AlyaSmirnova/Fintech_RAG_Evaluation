import os
import pytest
from dotenv import load_dotenv
from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_openai import ChatOpenAI

load_dotenv()

class HuggingFaceRouterJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.model = ChatOpenAI(
            base_url="https://router.huggingface.co/v1",
            api_key=os.getenv("HF_TOKEN"),
            model_name=os.getenv("MODEL_ID", "openai/gpt-oss-120b"),
            temperature=0.0
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str):
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str):
        response = await self.model.ainvoke(prompt)
        return response.content

@pytest.fixture(scope="session")
def hf_judge():
    """Фикстура инициализирует ИИ-судью один раз на всю тестовую сессию"""
    return HuggingFaceRouterJudge()
