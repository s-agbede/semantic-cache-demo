from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed runtime configuration."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "HR Semantic Cache Demo API"
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_MODEL")
    embedding_model: str = Field(default="text-embedding-ada-002", alias="EMBEDDING_MODEL")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_timeout_seconds: float = Field(default=20.0, alias="OLLAMA_TIMEOUT_SECONDS")

    redis_url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")
    redisvl_cache_name: str = Field(default="semantic-demo-cache", alias="REDISVL_CACHE_NAME")
    cache_similarity_threshold: float = Field(default=0.70, alias="CACHE_SIMILARITY_THRESHOLD")

    prompt_price_in_per_million: float = Field(default=0.15, alias="PROMPT_PRICE_PER_MILLION")
    completion_price_out_per_million: float = Field(default=0.60, alias="COMPLETION_PRICE_PER_MILLION")

    use_redisvl: bool = Field(default=True, alias="USE_REDISVL")

    enable_hr_rag: bool = Field(default=True, alias="ENABLE_HR_RAG")
    hr_policies_path: str = Field(default="hr_policies.md", alias="HR_POLICIES_PATH")
    hr_rag_top_k: int = Field(default=3, alias="HR_RAG_TOP_K")
    hr_rag_min_score: float = Field(default=0.25, alias="HR_RAG_MIN_SCORE")
    hr_rag_chunk_size: int = Field(default=600, alias="HR_RAG_CHUNK_SIZE")
    hr_rag_chunk_overlap: int = Field(default=100, alias="HR_RAG_CHUNK_OVERLAP")
    hr_rag_index_name: str = Field(default="hr-policies-rag", alias="HR_RAG_INDEX_NAME")
    hr_rag_index_prefix: str = Field(default="hr_policies_rag", alias="HR_RAG_INDEX_PREFIX")
    hr_rag_embedding_dims: int = Field(default=1536, alias="HR_RAG_EMBEDDING_DIMS")


settings = Settings()
