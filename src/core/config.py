from functools import lru_cache
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM 配置
    llm_api_base_url: str
    llm_api_api_key: SecretStr  # 使用 SecretStr 避免日志打印时泄露密钥
    llm_api_model: str

    # VLM 配置
    vlm_api_base_url: str
    vlm_api_api_key: SecretStr
    vlm_api_model: str

    # 读取 .env 文件配置
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,  # 忽略大小写
        extra="ignore",  # 忽略 .env 中未在模型中声明的多余变量
    )


# 单例导出或使用缓存函数获取
@lru_cache
def get_settings() -> Settings:
    return Settings()


# 直接导出全局实例
settings = get_settings()
