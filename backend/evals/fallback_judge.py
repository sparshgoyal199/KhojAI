# evals/fallback_judge.py
"""DeepEval judge backed by self-hosted vLLM on Modal (OpenAI-compatible)."""
import json
import os
import re
from typing import Optional

from deepeval.models import DeepEvalBaseLLM
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

# .env mein: MODAL_LLM_URL=https://<workspace>--qwen3-4b-server-serve.modal.run/v1
MODEL = "qwen3-4b"  # wahi naam jo --served-model-name mein diya tha


class FallbackJudge(DeepEvalBaseLLM):
    def __init__(self, model: str = MODEL, timeout: float = 300):
        url = os.getenv("MODAL_LLM_URL")
        key = os.getenv("MODAL_LLM_API_KEY")  # wahi value jo vllm-api-key Secret mein hai
        if not url or not key:
            raise RuntimeError("MODAL_LLM_URL / MODAL_LLM_API_KEY missing from environment")
        self.model = model
        self.last_model = model  # eval_retriever.py reads this
        # timeout 300: cold start pe pehli request mein model load hone ka time lagta hai
        self.client = OpenAI(base_url=url, api_key=key, max_retries=5, timeout=timeout)
        self.aclient = AsyncOpenAI(base_url=url, api_key=key, max_retries=5, timeout=timeout)
        self.usage_log = []
        self.prompt_log = []

    # ---- DeepEval interface (same as before)
    def load_model(self):
        return self.client

    def get_model_name(self) -> str:
        return self.model

    def generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        self.prompt_log.append(self._kwargs(prompt, schema)["messages"][0]["content"])
        r = self.client.chat.completions.create(**self._kwargs(prompt, schema))
        return self._parse(r.choices[0].message.content, schema)

    async def a_generate(self, prompt: str, schema: Optional[type[BaseModel]] = None):
        self.prompt_log.append(self._kwargs(prompt, schema)["messages"][0]["content"])
        r = await self.aclient.chat.completions.create(**self._kwargs(prompt, schema))
        self.usage_log.append((r.usage.prompt_tokens, r.usage.completion_tokens))
        return self._parse(r.choices[0].message.content, schema)

    # ---- internals
    def _kwargs(self, prompt: str, schema):
        kwargs = dict(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        if schema is not None:
            prompt += (
                "\n\nRespond with ONLY a valid JSON object matching this JSON schema. "
                "No markdown, no commentary:\n" + json.dumps(schema.model_json_schema())
            )
            kwargs["messages"] = [{"role": "user", "content": prompt}]
            # chhota model hai, to vLLM se JSON force karwao (optional, neeche note dekho)
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "judge_output", "schema": schema.model_json_schema()},
            }
        return kwargs

    @staticmethod
    def _parse(text: Optional[str], schema):
        text = (text or "").strip()
        if schema is None:
            return text
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("no JSON object in model output")
        return schema(**json.loads(text[start:end + 1]))