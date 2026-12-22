"""Google AI Studio Gemini API client and usage tracking utilities."""

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    from dotenv import load_dotenv, set_key
    DOTENV_AVAILABLE = True
except ImportError:
    DOTENV_AVAILABLE = False


logger = logging.getLogger(__name__)

# default pricing constants per 1,000,000 tokens (USD).
MODEL_PRICING = {
    "gemini-2.5-flash": {"prompt": 0.075, "candidates": 0.30},
    "gemini-1.5-flash": {"prompt": 0.075, "candidates": 0.30},
    "gemini-1.5-flash-8b": {"prompt": 0.0375, "candidates": 0.15},
    "gemini-2.5-pro": {"prompt": 1.25, "candidates": 5.00},
    "gemini-1.5-pro": {"prompt": 1.25, "candidates": 5.00},
}


class UsageTracker:
    """Thread-safe tracker for Gemini API request counts, token consumption, and costs."""

    def __init__(self, max_requests: int = 1500) -> None:
        """Initialize usage counters with a configurable request limit."""
        self._lock = threading.Lock()
        self.max_requests = max_requests
        self.requests_made = 0
        self.prompt_tokens = 0
        self.candidates_tokens = 0
        self.total_tokens = 0
        self.estimated_cost_usd = 0.0

    def record_usage(self, prompt_tokens: int, candidates_tokens: int, model_name: str) -> None:
        """Accumulate token counts and compute estimated cost for a completed request."""
        with self._lock:
            self.requests_made += 1
            self.prompt_tokens += prompt_tokens
            self.candidates_tokens += candidates_tokens
            self.total_tokens += (prompt_tokens + candidates_tokens)

            # lookup approximate model pricing per 1M tokens.
            clean_model = model_name.lower().replace("models/", "")
            pricing = MODEL_PRICING.get(clean_model, MODEL_PRICING["gemini-2.5-flash"])
            cost = (prompt_tokens / 1_000_000.0) * pricing["prompt"] + (candidates_tokens / 1_000_000.0) * pricing["candidates"]
            self.estimated_cost_usd += cost

    def get_summary(self) -> Dict[str, Any]:
        """Return a snapshot dictionary of current usage metrics."""
        with self._lock:
            pct = (self.requests_made / self.max_requests * 100.0) if self.max_requests > 0 else 0.0
            remaining = max(0, self.max_requests - self.requests_made)
            return {
                "requests_made": self.requests_made,
                "max_requests": self.max_requests,
                "remaining_requests": remaining,
                "pct_used": min(100.0, pct),
                "prompt_tokens": self.prompt_tokens,
                "candidates_tokens": self.candidates_tokens,
                "total_tokens": self.total_tokens,
                "estimated_cost_usd": self.estimated_cost_usd,
            }

    def reset(self) -> None:
        """Reset all counters to zero."""
        with self._lock:
            self.requests_made = 0
            self.prompt_tokens = 0
            self.candidates_tokens = 0
            self.total_tokens = 0
            self.estimated_cost_usd = 0.0


def load_env_file(env_file: Optional[Path] = None) -> None:
    """Load key-value pairs from a .env file into os.environ without overwriting existing variables."""
    target_env = env_file or Path(".env")
    if not target_env.exists():
        return
    if DOTENV_AVAILABLE:
        load_dotenv(dotenv_path=target_env, override=False)
        return
    # fallback manual key-value parser if python-dotenv is not installed.
    try:
        with open(target_env, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped and not stripped.startswith("#") and "=" in stripped:
                    k, v = stripped.split("=", 1)
                    k, v = k.strip(), v.strip().strip("'\"")
                    if k and k not in os.environ:
                        os.environ[k] = v
    except Exception as err:
        logger.warning(f"Could not manually parse {target_env}: {err}")


def get_env_bool(
    keys: Tuple[str, ...],
    default: bool = False,
    env_file: Optional[Path] = None,
) -> bool:
    """Read a boolean configuration flag from environment variables or .env file."""
    load_env_file(env_file)
    for key in keys:
        raw = os.environ.get(key)
        if raw is not None and raw.strip() != "":
            return raw.strip().lower() in ("1", "true", "yes", "on")
    return default


def get_trust_remote_code_from_env(
    default: bool = False,
    env_file: Optional[Path] = None,
) -> bool:
    """Read TRUST_REMOTE_CODE (or HF_TRUST_REMOTE_CODE) from environment or .env."""
    return get_env_bool(("TRUST_REMOTE_CODE", "HF_TRUST_REMOTE_CODE"), default=default, env_file=env_file)


def get_contact_email_from_env(
    default: str = "",
    env_file: Optional[Path] = None,
) -> str:
    """Read contact email (CONTACT_EMAIL, WIKIDATA_CONTACT_EMAIL, USER_EMAIL) from environment or .env."""
    load_env_file(env_file)
    for key in ("CONTACT_EMAIL", "WIKIDATA_CONTACT_EMAIL", "USER_EMAIL"):
        raw = os.environ.get(key)
        if raw is not None and raw.strip():
            return raw.strip()
    return default


def get_gemini_config(env_file: Optional[Path] = None) -> Tuple[Optional[str], str, int]:
    """Load Gemini configuration from environment variables or .env file.

    Returns:
        Tuple of (api_key, model_name, daily_request_limit).
    """
    load_env_file(env_file)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    if not model_name:
        model_name = "gemini-2.5-flash"

    try:
        daily_limit = int(os.environ.get("GEMINI_DAILY_REQUEST_LIMIT", 1500))
    except ValueError:
        daily_limit = 1500

    return (api_key, model_name, daily_limit)


def save_gemini_config(
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    env_file: Optional[Path] = None,
) -> None:
    """Save or update Gemini API key and model selection into the .env file."""
    target_env = env_file or Path(".env")
    if not target_env.exists():
        target_env.touch()

    if DOTENV_AVAILABLE:
        if api_key:
            set_key(str(target_env), "GEMINI_API_KEY", api_key)
            os.environ["GEMINI_API_KEY"] = api_key
        if model_name:
            set_key(str(target_env), "GEMINI_MODEL", model_name)
            os.environ["GEMINI_MODEL"] = model_name
    else:
        # manual .env updater if python-dotenv is not installed.
        existing_lines = []
        if target_env.exists():
            with open(target_env, "r", encoding="utf-8") as f:
                existing_lines = f.readlines()

        keys_to_set = {}
        if api_key:
            keys_to_set["GEMINI_API_KEY"] = api_key
            os.environ["GEMINI_API_KEY"] = api_key
        if model_name:
            keys_to_set["GEMINI_MODEL"] = model_name
            os.environ["GEMINI_MODEL"] = model_name

        updated = set()
        new_lines = []
        for line in existing_lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k, _ = stripped.split("=", 1)
                k = k.strip()
                if k in keys_to_set:
                    new_lines.append(f"{k}={keys_to_set[k]}\n")
                    updated.add(k)
                    continue
            new_lines.append(line)

        for k, v in keys_to_set.items():
            if k not in updated:
                new_lines.append(f"{k}={v}\n")

        with open(target_env, "w", encoding="utf-8") as f:
            f.writelines(new_lines)


def generate_gemini_content(
    api_key: str,
    model: str,
    user_prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.1,
    max_output_tokens: int = 1024,
    tracker: Optional[UsageTracker] = None,
    max_retries: int = 5,
) -> Tuple[str, Dict[str, Any]]:
    """Send an inference request to the Google AI Studio Gemini REST endpoint."""
    if not api_key:
        raise ValueError("Google AI Studio API key is missing. Please set GEMINI_API_KEY in .env or via the UI.")

    clean_model = model.strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/") :]

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={api_key}"

    # build request payload.
    payload: Dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_prompt}],
            }
        ],
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_output_tokens),
        },
    }

    if system_instruction and system_instruction.strip():
        payload["system_instruction"] = {
            "parts": [{"text": system_instruction.strip()}],
        }

    request_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=request_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                resp_bytes = response.read()
                resp_json = json.loads(resp_bytes.decode("utf-8"))

                # extract generated text.
                candidates = resp_json.get("candidates", [])
                text_content = ""
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        text_content = parts[0].get("text", "")

                # extract usage metadata.
                usage_meta = resp_json.get("usageMetadata", {})
                prompt_tok = usage_meta.get("promptTokenCount", 0)
                cand_tok = usage_meta.get("candidatesTokenCount", 0)
                total_tok = usage_meta.get("totalTokenCount", prompt_tok + cand_tok)

                usage_info = {
                    "prompt_tokens": prompt_tok,
                    "candidates_tokens": cand_tok,
                    "total_tokens": total_tok,
                }

                if tracker:
                    tracker.record_usage(prompt_tok, cand_tok, clean_model)

                return (text_content.strip(), usage_info)

        except urllib.error.HTTPError as http_err:
            last_error = http_err
            error_body = ""
            try:
                error_body = http_err.read().decode("utf-8")
            except Exception:
                pass

            # handle rate limits (429) or transient server errors (500, 503).
            if http_err.code in (429, 500, 503) and attempt < max_retries - 1:
                wait_time = (2 ** attempt) * 3
                if http_err.code == 429:
                    delay_match = re.search(r'retryDelay["\']?:\s*["\']?(\d+)', error_body)
                    if delay_match:
                        wait_time = max(wait_time, int(delay_match.group(1)) + 2)
                    else:
                        wait_time = max(wait_time, 25)
                logger.warning(f"Gemini API returned status {http_err.code}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue

            raise RuntimeError(f"Google AI Studio API error ({http_err.code}): {error_body or http_err.reason}")

        except Exception as err:
            last_error = err
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            raise RuntimeError(f"Gemini connection failed: {err}")

    raise RuntimeError(f"Gemini request failed after {max_retries} retries: {last_error}")


def test_gemini_connection(api_key: str, model: str = "gemini-2.5-flash") -> Tuple[bool, str]:
    """Perform a minimal test query to verify API key validity and model availability."""
    try:
        response_text, _ = generate_gemini_content(
            api_key=api_key,
            model=model,
            user_prompt="Reply with the single word OK.",
            system_instruction="You are a connection test agent.",
            temperature=0.0,
            max_output_tokens=10,
            max_retries=1,
        )
        return (True, f"Connected to Google AI Studio ({model}).")
    except Exception as err:
        return (False, f"Connection test failed: {err}")
