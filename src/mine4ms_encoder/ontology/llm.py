"""LLM client for the agents. Default: a local Ollama server (data stays on the machine).

Every call is cached (prompt hash -> response) in a JSONL file, so a rerun with the same inputs,
model and prompt version gives the same output without calling the model again, and the cache
is the record of what the model said.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # reasoning models (e.g. Qwen3)
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):] if "{" in text else text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a >= 0 and b > a:
            return json.loads(text[a:b + 1])
        raise


class CachedLLM:
    """Base class: subclasses implement _complete(system, user) -> str."""
    name = "base"

    def __init__(self, cache_path: str | Path | None = None):
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, str] = {}
        self.calls = self.hits = 0
        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        self.cache[r["key"]] = r["response"]

    def _key(self, system: str, user: str) -> str:
        return hashlib.sha256(json.dumps([self.name, system, user]).encode("utf-8")).hexdigest()

    def json(self, system: str, user: str) -> dict:
        key = self._key(system, user)
        if key in self.cache:
            self.hits += 1
            return parse_json(self.cache[key])
        last = None
        for attempt in range(3):
            try:
                text = self._complete(system, user)
                out = parse_json(text)
                break
            except (json.JSONDecodeError, LLMError) as exc:
                last = exc
                log.warning("LLM call failed (%s), retry %d", exc, attempt + 1)
                time.sleep(1 + attempt)
        else:
            raise LLMError(f"LLM gave no valid JSON after 3 tries: {last}")
        self.calls += 1
        self.cache[key] = text
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "model": self.name, "response": text}) + "\n")
        return out

    def _complete(self, system: str, user: str) -> str:  # pragma: no cover
        raise NotImplementedError


class OllamaLLM(CachedLLM):
    def __init__(self, model: str, url: str = "http://localhost:11434", temperature: float = 0.0,
                 timeout: int = 180, seed: int = 42, num_ctx: int = 8192, cache_path=None, think: bool = False):
        self.model, self.url, self.temperature, self.think = model, url.rstrip("/"), temperature, think
        self.timeout, self.seed, self.num_ctx = timeout, seed, num_ctx
        self.name = f"ollama:{model}" + (":think" if think else "")   # cache key includes thinking mode
        super().__init__(cache_path)

    def check(self) -> None:
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=10) as r:
                models = [m["name"] for m in json.loads(r.read()).get("models", [])]
        except (urllib.error.URLError, OSError) as exc:
            raise SystemExit(f"Ollama is not reachable at {self.url} ({exc}). Start it (`ollama serve`) "
                             f"and pull the model (`ollama pull {self.model}`).")
        if not any(m == self.model or m.split(":")[0] == self.model for m in models):
            raise SystemExit(f"Model {self.model!r} is not in Ollama (have: {models}). "
                             f"Run `ollama pull {self.model}`.")

    def _complete(self, system: str, user: str) -> str:
        body = {"model": self.model, "stream": False, "format": "json", "think": self.think,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx}}
        req = urllib.request.Request(self.url + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())["message"]["content"]
        except (urllib.error.URLError, OSError, KeyError) as exc:
            raise LLMError(str(exc))


def make_llm(cfg_llm) -> CachedLLM:
    if cfg_llm.backend != "ollama":
        raise SystemExit(f"Unknown ontology.llm.backend {cfg_llm.backend!r} (supported: ollama)")
    llm = OllamaLLM(cfg_llm.model, cfg_llm.url, cfg_llm.temperature, cfg_llm.timeout,
                    cfg_llm.get("seed", 42), cfg_llm.get("num_ctx", 8192), cfg_llm.cache,
                    bool(cfg_llm.get("think", False)))
    llm.check()
    return llm
