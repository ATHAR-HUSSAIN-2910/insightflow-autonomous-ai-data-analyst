from pydantic_settings import BaseSettings , SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str
    gemini_model : str
    max_file_size_mb : int
    max_rows : int
    max_columns : int
    backend_host : str
    backend_port : int




settings = Settings()


