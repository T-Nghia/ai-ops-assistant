"""
Config trung tâm. Mọi module khác import `settings` từ đây,
không đọc os.environ rải rác trong code.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM generation — chọn provider: anthropic | openai | gemini
    llm_provider: str = "anthropic"
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-4-6"
    openai_llm_model: str = "gpt-4o"
    gemini_llm_model: str = "gemini-3.1-flash-lite"

    # Embedding
    embedding_provider: str = "local"  # openai | gemini | local
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_api_key: str = ""
    gemini_embedding_model: str = "text-embedding-004"
    local_embedding_model: str = "BAAI/bge-large-en-v1.5"

    # Reranker
    reranker_provider: str = "local"  # cohere | local
    cohere_api_key: str = ""
    local_reranker_model: str = "BAAI/bge-reranker-large"

    # Infra
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "company_docs"
    postgres_dsn: str = "postgresql://aiops:aiops_pass@localhost:5432/aiops"
    redis_url: str = "redis://localhost:6379/0"

    # Observability
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"


settings = Settings()
