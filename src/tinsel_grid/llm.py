"""Multi-provider LLM & signed-in CLI bridge with persistent replay cache.

Supports:
  1. Direct HTTP APIs: OpenAI / OpenRouter (`OPENAI_API_KEY`), Gemini (`GEMINI_API_KEY`),
     Anthropic (`ANTHROPIC_API_KEY`), plus optional TypeSafe Jev (`JEV_API_KEY`).
  2. Signed-in local coding-agent CLIs (`claude -p`, `agy --no-server -p`) with zero tools
     and session secrets (`TABPFN_TOKEN`) stripped.
  3. Deterministic on-disk JSON replay cache (`outputs/llm_cache.json`) so judges can run
     the full interactive UI and recorded benchmarks with zero API keys.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = ROOT / "outputs" / "llm_cache.json"


def load_env_safely() -> None:
    home_env = Path.home() / ".env"
    if home_env.exists():
        load_dotenv(home_env, override=False)
    proj_env = ROOT / ".env"
    if proj_env.exists():
        load_dotenv(proj_env, override=False)


def extract_json_object(raw: str) -> dict[str, Any]:
    """Extract the first valid JSON object from an LLM response string."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty LLM response.")
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        return json.loads(fence.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])
    return json.loads(text)


class LLMBridge:
    """Unified JSON-generating LLM client with transparent replay caching."""

    def __init__(
        self,
        provider: str = "auto",
        cache_path: Path | None = DEFAULT_CACHE_PATH,
        use_cache: bool = True,
        allow_live: bool = True,
    ) -> None:
        load_env_safely()
        self.provider = provider
        self.cache_path = cache_path
        self.use_cache = use_cache
        self.offline = os.environ.get("TINSEL_OFFLINE", "").strip().lower() in ("1", "true", "yes")
        self.allow_live = allow_live and not self.offline
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        if self.cache_path and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text())
            except json.JSONDecodeError:
                self._cache = {}

    def _cache_key(self, namespace: str, system: str, prompt: str) -> str:
        h = hashlib.sha256()
        h.update(namespace.encode("utf-8"))
        h.update(b"\x00")
        h.update(system.encode("utf-8"))
        h.update(b"\x00")
        h.update(prompt.encode("utf-8"))
        return f"{namespace}:{h.hexdigest()[:20]}"

    def _save_cache(self) -> None:
        if not self.cache_path or self.offline:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2, sort_keys=True))

    def detect_provider(self) -> str | None:
        if self.offline:
            return None
        if self.provider != "auto":
            return None if self.provider == "none" else self.provider
        forced = os.environ.get("TINSEL_LLM_PROVIDER", "").strip().lower()
        if forced and forced != "auto":
            return None if forced == "none" else forced
        if os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY"):
            return "openai"
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            return "gemini"
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"
        if shutil.which("claude"):
            return "claude_cli"
        if shutil.which("agy"):
            return "agy_cli"
        return None

    def complete_json(
        self,
        *,
        namespace: str,
        system: str,
        prompt: str,
        timeout_s: float = 45.0,
    ) -> tuple[dict[str, Any], str, float]:
        """Return `(parsed_json, source_label, latency_ms)`."""
        key = self._cache_key(namespace, system, prompt)
        if self.use_cache:
            with self._lock:
                if key in self._cache:
                    entry = self._cache[key]
                    return entry["data"], f"cached({entry.get('source', 'llm')})", 0.2

        if not self.allow_live:
            raise RuntimeError(f"Live LLM disabled and prompt {key} not in replay cache.")

        prov = self.detect_provider()
        if prov is None:
            raise RuntimeError("No live LLM credentials or signed-in CLI available.")

        t0 = time.perf_counter()
        if prov == "openai":
            raw, src = self._call_openai(system, prompt, timeout_s)
        elif prov == "gemini":
            raw, src = self._call_gemini(system, prompt, timeout_s)
        elif prov == "anthropic":
            raw, src = self._call_anthropic(system, prompt, timeout_s)
        elif prov == "claude_cli":
            raw, src = self._call_claude_cli(system, prompt, timeout_s)
        elif prov == "agy_cli":
            raw, src = self._call_agy_cli(system, prompt, timeout_s)
        else:
            raise RuntimeError(f"Unknown LLM provider: {prov!r}")

        dt_ms = (time.perf_counter() - t0) * 1000.0
        parsed = extract_json_object(raw)
        if self.use_cache:
            with self._lock:
                self._cache[key] = {"data": parsed, "source": src, "latency_ms": round(dt_ms, 1)}
                self._save_cache()
        return parsed, src, dt_ms

    def _call_openai(self, system: str, prompt: str, timeout_s: float) -> tuple[str, str]:
        is_or = bool(os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY"))
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
        base_url = os.environ.get(
            "OPENAI_BASE_URL",
            "https://openrouter.ai/api/v1" if is_or else "https://api.openai.com/v1",
        ).rstrip("/")
        model = os.environ.get("TINSEL_LLM_MODEL") or ("openai/gpt-4o-mini" if is_or else "gpt-4o-mini")
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return text, f"openai:{model}"

    def _call_gemini(self, system: str, prompt: str, timeout_s: float) -> tuple[str, str]:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        model = os.environ.get("TINSEL_LLM_MODEL") or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        resp = httpx.post(
            url,
            params={"key": api_key},
            json={
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return text, f"gemini:{model}"

    def _call_anthropic(self, system: str, prompt: str, timeout_s: float) -> tuple[str, str]:
        api_key = os.environ.get("ANTHROPIC_API_KEY") or ""
        model = os.environ.get("TINSEL_LLM_MODEL") or "claude-sonnet-5-6"
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 4096,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        text = "".join(b.get("text", "") for b in resp.json()["content"] if b.get("type") == "text")
        return text, f"anthropic:{model}"

    def _call_claude_cli(self, system: str, prompt: str, timeout_s: float) -> tuple[str, str]:
        exe = shutil.which("claude")
        if not exe:
            raise RuntimeError("claude CLI not found")
        clean_env = {k: v for k, v in os.environ.items() if k not in ("TABPFN_TOKEN", "TABPFN_API_KEY")}
        model = os.environ.get("TINSEL_LLM_MODEL") or "sonnet"
        with tempfile.TemporaryDirectory(prefix="tinsel-claude-") as tmp:
            proc = subprocess.run(
                [
                    exe,
                    "-p",
                    "--output-format",
                    "json",
                    "--tools",
                    "",
                    "--setting-sources",
                    "",
                    "--model",
                    model,
                    "--system-prompt",
                    system,
                    prompt,
                ],
                cwd=tmp,
                env=clean_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI exited {proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}")
        payload = json.loads(proc.stdout)
        result_text = str(payload.get("result") or "")
        return result_text, f"claude-cli:{model}"

    def _call_agy_cli(self, system: str, prompt: str, timeout_s: float) -> tuple[str, str]:
        exe = shutil.which("agy")
        if not exe:
            raise RuntimeError("agy CLI not found")
        clean_env = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "LANG")
            if k in os.environ
        }
        clean_env["AGY_CLI_GRAPHICS"] = "off"
        clean_env["AGY_CLI_OSC94"] = "off"
        combined = f"[System Instructions]\n{system}\n\n{prompt}"
        with tempfile.TemporaryDirectory(prefix="tinsel-agy-") as tmp:
            proc = subprocess.run(
                [
                    exe,
                    "--no-server",
                    "--output-format",
                    "json",
                    "--disable-slash-commands",
                    "-p",
                    combined,
                ],
                cwd=tmp,
                env=clean_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"agy CLI exited {proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}")
        payload = json.loads(proc.stdout)
        return str(payload.get("response") or ""), "agy-cli"


def query_jev_router(
    question: str,
    profile_dict: dict[str, Any],
    timeout_s: float = 10.0,
) -> tuple[str, dict[str, float], float] | None:
    """Optional TypeSafe Jev System-1 decision model adapter (`JEV_API_KEY` or `TYPESAFE_API_KEY`)."""
    load_env_safely()
    jev_key = os.environ.get("JEV_API_KEY") or os.environ.get("TYPESAFE_API_KEY")
    if not jev_key:
        return None
    t0 = time.perf_counter()
    resp = httpx.post(
        "https://api.typesafe.ai/v1/systemone",
        headers={"Authorization": f"Bearer {jev_key}"},
        json={
            "model": "jev-1.13.0",
            "state": {
                "user_question": question,
                "table_profile": profile_dict,
            },
            "questions": {
                "epistemic_route": {
                    "type": "choice",
                    "instructions": (
                        "Classify how a predictive spreadsheet agent should evaluate user_question on table_profile."
                    ),
                    "choices": {
                        "lookup": "Answer is an exact lookup, filter, or aggregation of values already recorded in the table.",
                        "predict": "Answer predicts missing or future values of a target column with TabPFN.",
                        "audit": "Answer evaluates whether a filled row's value is overpriced, anomalous, or what-if changed using TabPFN.",
                        "compound": "Answer combines looked-up inventory/supply columns with a TabPFN demand prediction (e.g. stockout probability).",
                        "ambiguous": "Question has two distinct meanings (e.g. past performance vs future forecast) or matches multiple entities.",
                        "out_of_scope": "Required concept or column is completely absent from the table.",
                    },
                }
            },
        },
        timeout=timeout_s,
    )
    resp.raise_for_status()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ans = resp.json()["answers"]["epistemic_route"]
    probs: dict[str, float] = ans.get("choices") or ans.get("probabilities") or {}
    if not probs:
        return None
    best = max(probs, key=probs.get)
    return best, probs, dt_ms
