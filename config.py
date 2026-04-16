import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    data_dir: str = "data"
    output_dir: str = "outputs"

    # OpenRouter settings
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_url: str = "https://openrouter.ai/api/v1/chat/completions"
    llm_model: str = "openai/gpt-4o-mini"

    def validate(self):
        issues = []

        if not Path(self.data_dir).exists():
            issues.append(f"Data directory does not exist: {self.data_dir}")

        if not Path(self.output_dir).exists():
            Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        return issues


settings = Settings()