from pydantic import BaseModel, Field
from typing import List


class FintechResponse(BaseModel):
    answer: str = Field(
        description="Подробный, вежливый ответ клиенту на русском языке, основанный ТОЛЬКО на предоставленном финансовом контексте."
    )
    confidence_score: float = Field(
        description="Оценка уверенности модели в том, что в контексте есть точный ответ. Значение от 0.0 до 1.0."
    )
    applied_rules: List[str] = Field(
        description="Список конкретных числовых лимитов, ставок или условий из регламента, которые были использованы (например: ['лимит кэшбэка 5000 руб', 'базовая ставка 24.9%'])."
    )
