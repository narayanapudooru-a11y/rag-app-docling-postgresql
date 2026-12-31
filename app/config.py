from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str
    openai_api_key: str
    embedding_model: str = "qwen3-embedding:4b"
    embedding_dimensions: int = 1536
    max_upload_mb: int = 25

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )


settings = Settings()