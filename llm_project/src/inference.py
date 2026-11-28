"""Small, provider-neutral generation interfaces with optional backends."""

from __future__ import annotations

import os
from typing import Any, Protocol, Sequence


class GenerationClient(Protocol):
    """Interface implemented by text-generation backends."""

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate one response for a prompt."""


class TransformersGenerator:
    """Lazy-loading wrapper around a Hugging Face text-generation pipeline."""

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline

    @classmethod
    def from_pretrained(
        cls, model_name: str | None = None, *, device: str | int = "auto", **kwargs: Any
    ) -> "TransformersGenerator":
        from transformers import pipeline

        model_name = model_name or os.getenv("MODEL_NAME", "google/flan-t5-small")
        pipeline_kwargs = dict(kwargs)
        if device != "auto":
            pipeline_kwargs["device"] = device
        task = pipeline_kwargs.pop("task", "text2text-generation")
        return cls(pipeline(task, model=model_name, **pipeline_kwargs))

    def generate(self, prompt: str, **kwargs: Any) -> str:
        result = self.pipeline(prompt, **kwargs)
        if not result:
            return ""
        item = result[0]
        return str(item.get("generated_text", item.get("summary_text", "")))


class OpenAIChatGenerator:
    """OpenAI chat-completions adapter; requires OPENAI_API_KEY."""

    def __init__(self, model: str | None = None, **client_kwargs: Any) -> None:
        from openai import OpenAI

        self.client = OpenAI(**client_kwargs)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def generate(self, prompt: str, **kwargs: Any) -> str:
        response = self.client.chat.completions.create(
            model=kwargs.pop("model", self.model),
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        content = response.choices[0].message.content
        return content or ""


def batch_inference(
    client: GenerationClient, prompts: Sequence[str], **kwargs: Any
) -> list[str]:
    """Generate one output for each prompt in input order."""
    return [client.generate(prompt, **kwargs) for prompt in prompts]
