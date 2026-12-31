
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


# Load environment variables into the process environment.
# This makes them accessible to LangSmith as well.
load_dotenv()


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )

    gemini_api_key: str
    gemini_model: str

    max_file_size_mb: int
    max_rows: int
    max_columns: int

    backend_host: str
    backend_port: int


settings = Settings()
