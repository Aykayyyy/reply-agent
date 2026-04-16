import time
from dataclasses import dataclass, field


@dataclass
class ResourceManager:
    start_time: float = field(default_factory=time.time)
    llm_calls: int = 0
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    agent_timings: dict[str, float] = field(default_factory=dict)

    def record_llm_call(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.llm_calls += 1
        self.estimated_input_tokens += input_tokens
        self.estimated_output_tokens += output_tokens

    def record_agent_time(self, agent_name: str, duration_seconds: float) -> None:
        self.agent_timings[agent_name] = self.agent_timings.get(agent_name, 0.0) + duration_seconds

    def total_runtime(self) -> float:
        return time.time() - self.start_time

    def summary(self) -> dict:
        return {
            "llm_calls": self.llm_calls,
            "estimated_input_tokens": self.estimated_input_tokens,
            "estimated_output_tokens": self.estimated_output_tokens,
            "agent_timings": self.agent_timings,
            "total_runtime_seconds": round(self.total_runtime(), 3),
        }