"""Swappable LLM layer.

Everything above this module (RAG, extraction, judging) talks to the small
:class:`LLM` protocol, so a different provider (a local model via Ollama /
vLLM, another hosted API) only needs one new class with ``complete`` and
``complete_json``; prompts and citation handling don't change.

Implementations:

* :class:`LocalLlamaLLM` - **default**: an open-weights model (Qwen2.5-3B-Instruct,
  4-bit GGUF) run on CPU with llama.cpp. Free, offline, no data leaves the machine.
* :class:`AnthropicLLM` - Claude via the official ``anthropic`` SDK (optional, paid).
* :class:`ExtractiveLLM` - offline, deterministic stand-in that answers by
  quoting the top passages. It makes the app and the tests runnable without an
  API key and doubles as an "extractive" baseline. It never invents text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResponse:
    """Text plus token accounting (used for cost estimates)."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    extra: dict = field(default_factory=dict)


class LLM(Protocol):
    """Minimal interface every provider implements."""

    name: str

    def complete(self, system: str, user: str, *, max_tokens: int = 4000, effort: str | None = None) -> LLMResponse:
        """Free-text completion."""

    def complete_json(
        self, system: str, user: str, schema: type[T], *, max_tokens: int = 4000, effort: str | None = None
    ) -> tuple[T, LLMResponse]:
        """Completion constrained to (and validated against) a Pydantic schema."""


class LLMRefusal(RuntimeError):
    """The model declined the request (``stop_reason == "refusal"``)."""


class AnthropicLLM:
    """Claude through the Anthropic Messages API.

    * Credentials are resolved by the SDK (``ANTHROPIC_API_KEY`` env var or an
      ``ant auth login`` profile) - never passed around in code.
    * ``effort`` controls reasoning depth / token spend (``low`` ... ``max``).
    * ``use_server_fallbacks`` opts into the API's server-side refusal fallback
      (beta) so a rare false-positive safety decline on, e.g., a question about
      an explosion is retried on a fallback model instead of failing.
    """

    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, model: str, use_server_fallbacks: bool = True, max_retries: int = 4) -> None:
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=max_retries)
        self.model = model
        self.name = f"anthropic:{model}"
        self.use_server_fallbacks = use_server_fallbacks

    @staticmethod
    def _text(resp) -> str:
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    def _wrap(self, resp) -> LLMResponse:
        if resp.stop_reason == "refusal":
            cat = getattr(getattr(resp, "stop_details", None), "category", None)
            raise LLMRefusal(f"model declined (category={cat})")
        u = resp.usage
        return LLMResponse(
            self._text(resp), resp.model, u.input_tokens or 0, u.output_tokens or 0, resp.stop_reason or ""
        )

    def complete(self, system: str, user: str, *, max_tokens: int = 4000, effort: str | None = None) -> LLMResponse:
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if effort:
            kwargs["output_config"] = {"effort": effort}
        if self.use_server_fallbacks:
            resp = self.client.beta.messages.create(betas=[self.FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        return self._wrap(resp)

    def complete_json(
        self, system: str, user: str, schema: type[T], *, max_tokens: int = 4000, effort: str | None = None
    ) -> tuple[T, LLMResponse]:
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        if effort:
            kwargs["output_config"] = {"effort": effort}
        resp = self.client.messages.parse(**kwargs)
        wrapped = self._wrap(resp)
        parsed = resp.parsed_output
        if parsed is None:  # e.g. max_tokens hit
            parsed = schema.model_validate_json(wrapped.text)
        return parsed, wrapped


class LocalLlamaLLM:
    """Open-weights model on CPU via ``llama-cpp-python`` (GGUF, 4-bit quantised).

    * Model weights are fetched once from the Hugging Face Hub and cached.
    * ``temperature=0`` for reproducible evaluation runs.
    * :meth:`complete_json` uses llama.cpp's JSON-schema grammar, so the output
      is *guaranteed* to parse into the Pydantic schema (constrained decoding).
    * ``effort`` is accepted for interface compatibility and ignored.
    """

    def __init__(self, repo_id: str, filename: str, n_ctx: int = 8192, n_threads: int | None = None) -> None:
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama

        path = hf_hub_download(repo_id, filename)
        self.llm = Llama(model_path=path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
        self.model = filename.removesuffix(".gguf")
        self.name = f"local:{self.model}"

    def _chat(self, system: str, user: str, max_tokens: int, **kw) -> LLMResponse:
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=0.0,
            **kw,
        )
        u = out.get("usage", {})
        choice = out["choices"][0]
        return LLMResponse(
            (choice["message"].get("content") or "").strip(),
            self.model,
            u.get("prompt_tokens", 0),
            u.get("completion_tokens", 0),
            choice.get("finish_reason") or "",
        )

    def complete(self, system: str, user: str, *, max_tokens: int = 4000, effort: str | None = None) -> LLMResponse:
        return self._chat(system, user, min(max_tokens, 1500))

    def complete_json(
        self, system: str, user: str, schema: type[T], *, max_tokens: int = 4000, effort: str | None = None
    ) -> tuple[T, LLMResponse]:
        resp = self._chat(
            system,
            user,
            min(max_tokens, 1500),
            response_format={"type": "json_object", "schema": schema.model_json_schema()},
            repeat_penalty=1.1,
        )
        return schema.model_validate_json(resp.text), resp


class ExtractiveLLM:
    """Offline stand-in: answers by quoting the best-matching sentences of the supplied sources.

    It understands the ``[S1]`` source blocks produced by :mod:`psrag.rag`, so the
    full pipeline (citations, UI, evaluation plumbing) works without network.
    """

    name = "extractive:offline"

    def complete(self, system: str, user: str, *, max_tokens: int = 4000, effort: str | None = None) -> LLMResponse:
        sources = re.findall(r'<source id="(S\d+)"[^>]*>\n?(.*?)</source>', user, re.S)
        q = re.search(r"<question>\s*(.*?)\s*</question>", user, re.S)
        if not sources:
            return LLMResponse("I don't know - no sources were provided.", self.name)
        qtok = set(re.findall(r"[a-z0-9]{3,}", (q.group(1) if q else "").lower()))
        scored = []
        for sid, txt in sources:
            for sent in re.split(r"(?<=[.!?])\s+", txt.strip()):
                overlap = len(qtok & set(re.findall(r"[a-z0-9]{3,}", sent.lower())))
                if len(sent.split()) >= 6:
                    scored.append((overlap, sid, sent.strip()))
        scored.sort(key=lambda x: -x[0])
        best = [f"{s} [{sid}]" for _, sid, s in scored[:3]]
        text = "Extractive answer (offline mode, no LLM): " + " ".join(best)
        return LLMResponse(text, self.name)

    def complete_json(self, system, user, schema, *, max_tokens=4000, effort=None):  # pragma: no cover
        raise NotImplementedError("structured extraction needs a real LLM provider")


def get_llm(cfg, role: str = "generation") -> LLM:
    """Factory: build the provider for ``role`` in {generation, extraction, judge} from config."""
    c = cfg["llm"]
    if c["provider"] == "echo":
        return ExtractiveLLM()
    if c["provider"] == "local":
        loc = c["local"]
        return _local_cached(loc["repo_id"], loc["filename"], loc.get("n_ctx", 8192), loc.get("n_threads"))
    if c["provider"] == "anthropic":
        return AnthropicLLM(c[f"{role}_model"], use_server_fallbacks=c.get("use_server_fallbacks", True))
    raise ValueError(f"unknown llm provider {c['provider']}")


_LOCAL: dict[tuple, LocalLlamaLLM] = {}


def _local_cached(repo_id: str, filename: str, n_ctx: int, n_threads: int | None) -> LocalLlamaLLM:
    """One model instance per process (loading weights takes seconds and ~2.5 GB RAM)."""
    key = (repo_id, filename, n_ctx, n_threads)
    if key not in _LOCAL:
        _LOCAL[key] = LocalLlamaLLM(repo_id, filename, n_ctx, n_threads)
    return _LOCAL[key]


def effort_for(cfg, role: str) -> str | None:
    return cfg["llm"].get(f"{role}_effort")
