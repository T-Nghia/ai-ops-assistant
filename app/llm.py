"""
Abstraction cho LLM generation — chọn qua LLM_PROVIDER trong .env.
Giống hệt cách app/rag/embedding.py làm với embedding, để bạn so sánh
chất lượng/chi phí/tốc độ giữa Claude, GPT, Gemini chỉ bằng cách đổi .env,
không sửa app/main.py hay app/eval/ragas_eval.py.
"""
from abc import ABC, abstractmethod
from functools import lru_cache

from app.config import settings


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, system: str, user_message: str, max_tokens: int = 800) -> str:
        """Nhận system prompt + user message, trả về text câu trả lời."""
        ...


class AnthropicLLM(LLMProvider):
    def __init__(self):
        from anthropic import Anthropic
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.llm_model

    def generate(self, system: str, user_message: str, max_tokens: int = 800) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user_message}],
        )
        return message.content[0].text


class OpenAILLM(LLMProvider):
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_llm_model

    def generate(self, system: str, user_message: str, max_tokens: int = 800) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        )
        return completion.choices[0].message.content


class GeminiLLM(LLMProvider):
    def __init__(self):
        import google.generativeai as genai
        genai.configure(api_key=settings.gemini_api_key)
        self.model = genai.GenerativeModel(
            model_name=settings.gemini_llm_model,
            system_instruction=None,  # set động ở generate() vì system có thể đổi theo request
        )
        self._genai = genai

    def generate(self, system: str, user_message: str, max_tokens: int = 800) -> str:
        model = self._genai.GenerativeModel(
            model_name=settings.gemini_llm_model,
            system_instruction=system,
        )
        response = model.generate_content(
            user_message,
            generation_config={"max_output_tokens": max_tokens},
        )
        return response.text


@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:
    """Cache instance — tránh tạo lại client mỗi request."""
    provider = settings.llm_provider.lower()
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "openai":
        return OpenAILLM()
    if provider == "gemini":
        return GeminiLLM()
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
