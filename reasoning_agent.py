import time
import json
from typing import Any

import requests

from utils.config import settings
from utils.resource_manager import ResourceManager


class ReasoningAgent:
    def __init__(self, resource_manager: ResourceManager):
        self.resource_manager = resource_manager

    def call_llm(self, prompt: str) -> str:
        if not settings.openrouter_api_key:
            return "Reasoning skipped: OPENROUTER_API_KEY is missing."

        url = f"{settings.openrouter_base_url}/chat/completions"

        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": settings.reasoning_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a financial fraud analyst. Be concise and practical."
                },
                {
                    "role": "user",
                    "content": prompt
                },
            ],
        }

        try:
            response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=60)
            data = response.json()
        except Exception as e:
            return f"Reasoning failed: request error -> {str(e)}"

        if "choices" not in data:
            return f"Reasoning failed: OpenRouter response did not contain choices. Response: {data}"

        self.resource_manager.record_llm_call(
            input_tokens=50,
            output_tokens=100
        )

        return data["choices"][0]["message"]["content"]

    def run(self, fusion_result: dict[str, Any]) -> dict[str, Any]:
        start = time.time()

        top = fusion_result["top_candidates"][:5]

        prompt = f"""
Review the following suspicious financial transactions.

Identify whether the patterns resemble:
- fraud rings
- laundering hubs
- coordinated suspicious activity
- or benign high-value transfers

Transactions:
{top}

Return a short fraud analysis.
"""

        analysis = self.call_llm(prompt)

        result = {
            "status": "ok",
            "analysis": analysis,
        }

        self.resource_manager.record_agent_time(
            "ReasoningAgent",
            time.time() - start
        )

        return result