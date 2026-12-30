from typing import Any, Dict, List
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

import tiktoken

# pricing
INPUT_COST_PER_M = 0.17
OUTPUT_COST_PER_M = 0.36


def get_gpt_oss_encoding() -> tiktoken.Encoding:
    """Loads o200k_harmony (native for gpt-oss-20b), falling back to o200k_base."""
    try:
        return tiktoken.get_encoding("o200k_harmony")
    except ValueError:
        return tiktoken.get_encoding("o200k_base")


class GroqGptOssCostCallback(BaseCallbackHandler):

    def __init__(self):
        self.encoding = get_gpt_oss_encoding()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_cost = 0.0
        self._pending_prompt_tokens = 0

    def _count(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
    
        self._pending_prompt_tokens = sum(self._count(p) for p in prompts)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        usage = None

      
        for generations in response.generations:
            for gen in generations:
                msg = getattr(gen, "message", None)
                if msg and getattr(msg, "usage_metadata", None):
                    usage = msg.usage_metadata
                    break

        if usage:
            self.prompt_tokens += usage.get("input_tokens", 0)
            self.completion_tokens += usage.get("output_tokens", 0)
        else:
            # 2. Fallback to tiktoken count (e.g., if streaming without usage metadata)
            self.prompt_tokens += self._pending_prompt_tokens
            for generations in response.generations:
                for gen in generations:
                    self.completion_tokens += self._count(gen.text)

        self._pending_prompt_tokens = 0

        # Calculate cumulative cost in USD
        input_cost = (self.prompt_tokens / 1_000_000) * INPUT_COST_PER_M
        output_cost = (self.completion_tokens / 1_000_000) * OUTPUT_COST_PER_M
        self.total_cost = input_cost + output_cost


