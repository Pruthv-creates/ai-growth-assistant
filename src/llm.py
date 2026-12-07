"""Thin Groq LLM wrapper. Returns None when no key is set so callers can fall back."""
from __future__ import annotations

import os
import re

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


class LLM:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or GROQ_MODEL
        self.client = None
        self.error = None
        if self.api_key:
            try:
                from groq import Groq
                self.client = Groq(api_key=self.api_key)
            except Exception as e:  # pragma: no cover
                self.error = str(e)

    @property
    def available(self) -> bool:
        return self.client is not None

    def chat(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 700,
             json_mode: bool = False) -> str | None:
        if not self.available:
            return None
        kwargs = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            text = resp.choices[0].message.content or ""
            # some models (e.g. gpt-oss) cite as 【D7】 or 【D7†L2】: normalise to [D7] for the citation check
            return re.sub(r"【\s*(D\d+)[^】]*】", r"[\1]", text)
        except Exception as e:
            self.error = str(e)
            return None
