"""Object-oriented multi-model prompt dispatcher backed by validated JSON model configs.

Each ``PromptDispatcher`` instance is constructed from an immutable ``ModelPromptConfig``
object (loaded and strictly validated from ``model_prompt_configs.json`` or any
user-edited JSON file), composing family-specific ``ThinkingStrategy`` and
``ToolCallParser`` strategy objects while adhering to the Hugging Face
``apply_chat_template`` and OpenAI JSON Schema ``tools`` standard.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
import copy
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import uuid

logger = logging.getLogger(__name__)


_LOCAL_CONFIG_PATH = Path(__file__).resolve().parent / "model_prompt_configs.json"
_ROOT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "model_prompt_configs.json"
DEFAULT_CONFIG_PATH = _ROOT_CONFIG_PATH if _ROOT_CONFIG_PATH.exists() else _LOCAL_CONFIG_PATH

SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.0"})
VALID_THINKING_MODES = frozenset({"none", "kwarg_enable_thinking", "kwarg_thinking", "system_tag", "always_strip"})
VALID_TOOL_MODES = frozenset({"native", "react"})
VALID_TOOL_KWARGS = frozenset({"tools", "xml_tools", "available_tools"})
VALID_TOOL_PARSERS = frozenset({
    "hermes_xml",
    "llama3_json",
    "phi4_json",
    "granite_json",
    "mistral_json",
    "gemma4_dsl",
    "react",
})

DEFAULT_KNOWN_TOOL_NAMES = frozenset({
    "search_items",
    "get_item",
    "get_statements",
    "get_instance_and_subclass_hierarchy",
    "execute_sparql",
    "search_properties",
})


class ConfigValidationError(ValueError):
    """Raised when a model prompt configuration JSON file fails syntax or schema validation."""

    def __init__(self, source: Union[str, Path], errors: Sequence[str]):
        self.source = str(source)
        self.errors = list(errors)
        joined = "\n  - ".join(self.errors)
        super().__init__(f"Invalid prompt dispatcher configuration in '{self.source}':\n  - {joined}")


def str_to_bool(value: Any) -> bool:
    """Convert CLI string or boolean values to bool for argparse flags."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "on"):
        return True
    if text in ("false", "0", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value (true/false), got: {value!r}")


def format_unsupported_thinking_warning(model_name: str) -> str:
    """Return the exact terminal warning when --enable_thinking is requested on an unsupported model."""
    clean_name = (model_name or "unknown").strip()
    return f"Model {clean_name} does not support thinking, --enable_thinking is ignored and defaults to false"


# ---------------------------------------------------------------------------
# Immutable configuration value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenConfig:
    """Special control token configuration for a model family."""

    bos_token: Optional[str] = None
    eos_tokens: Tuple[str, ...] = ()
    tool_call_open: Optional[str] = None
    tool_call_close: Optional[str] = None
    think_open: Optional[str] = None
    think_close: Optional[str] = None
    response_open: Optional[str] = None
    response_close: Optional[str] = None


@dataclass(frozen=True)
class ThinkingConfig:
    """Thinking / chain-of-thought control configuration for a model family."""

    supported: bool = False
    mode: str = "none"
    enable_tag: Optional[str] = None
    disable_tag: Optional[str] = None


@dataclass(frozen=True)
class ToolConfig:
    """Tool-calling mode and wire-format parser configuration for a model family."""

    mode: str = "react"
    kwarg_name: str = "tools"
    parser: str = "react"


@dataclass(frozen=True)
class ModelPromptConfig:
    """Complete, validated prompting configuration for a single model family."""

    family: str
    exact_models: Tuple[str, ...] = ()
    match_patterns: Tuple[str, ...] = ()
    model_types: Tuple[str, ...] = ()
    supports_system_role: bool = True
    compact_prompt: bool = False
    tokens: TokenConfig = field(default_factory=TokenConfig)
    thinking: ThinkingConfig = field(default_factory=ThinkingConfig)
    tools: ToolConfig = field(default_factory=ToolConfig)
    add_special_tokens_with_template: bool = False

    # Convenience properties for concise read access.
    @property
    def supports_thinking(self) -> bool:
        return self.thinking.supported

    @property
    def thinking_mode(self) -> str:
        return self.thinking.mode

    @property
    def tool_mode(self) -> str:
        return self.tools.mode

    @property
    def tools_kwarg_name(self) -> str:
        return self.tools.kwarg_name

    @property
    def tool_call_format(self) -> str:
        return self.tools.parser

    @property
    def extra_stop_tokens(self) -> Tuple[str, ...]:
        return self.tokens.eos_tokens

    def with_overrides(
        self,
        *,
        supports_system_role: Optional[bool] = None,
        tokens: Optional[TokenConfig] = None,
        thinking: Optional[ThinkingConfig] = None,
        tools: Optional[ToolConfig] = None,
    ) -> "ModelPromptConfig":
        """Return a new immutable ModelPromptConfig with selected runtime overrides applied."""
        return ModelPromptConfig(
            family=self.family,
            exact_models=self.exact_models,
            match_patterns=self.match_patterns,
            model_types=self.model_types,
            supports_system_role=self.supports_system_role if supports_system_role is None else supports_system_role,
            compact_prompt=self.compact_prompt,
            tokens=self.tokens if tokens is None else tokens,
            thinking=self.thinking if thinking is None else thinking,
            tools=self.tools if tools is None else tools,
            add_special_tokens_with_template=self.add_special_tokens_with_template,
        )


@dataclass
class ToolCall:
    """Normalized tool invocation parsed from any supported model output format."""

    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    call_id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:8]}")


@dataclass
class ParsedModelOutput:
    """Structured result of decoding and parsing a local model generation."""

    raw_text: str
    visible_text: str
    thinking_text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Strict JSON configuration validator & registry
# ---------------------------------------------------------------------------


class PromptConfigValidator:
    """Strict zero-dependency validator for model_prompt_configs.json files."""

    ROOT_REQUIRED_KEYS = frozenset({"schema_version", "default_family", "models"})
    ROOT_ALLOWED_KEYS = ROOT_REQUIRED_KEYS

    MODEL_REQUIRED_KEYS = frozenset({
        "exact_models",
        "match_patterns",
        "model_types",
        "supports_system_role",
        "compact_prompt",
        "tokens",
        "thinking",
        "tools",
    })
    MODEL_ALLOWED_KEYS = MODEL_REQUIRED_KEYS | frozenset({"generation_defaults"})

    TOKENS_ALLOWED_KEYS = frozenset({
        "bos_token",
        "eos_tokens",
        "tool_call_open",
        "tool_call_close",
        "think_open",
        "think_close",
        "response_open",
        "response_close",
    })
    THINKING_REQUIRED_KEYS = frozenset({"supported", "mode"})
    THINKING_ALLOWED_KEYS = THINKING_REQUIRED_KEYS | frozenset({"enable_tag", "disable_tag"})

    TOOLS_REQUIRED_KEYS = frozenset({"mode", "kwarg_name", "parser"})
    TOOLS_ALLOWED_KEYS = TOOLS_REQUIRED_KEYS

    GEN_DEFAULTS_ALLOWED_KEYS = frozenset({"add_special_tokens_with_template"})

    @staticmethod
    def _is_strict_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    @staticmethod
    def _validate_optional_nonempty_str(value: Any, path: str, errors: List[str]) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{path}: expected non-empty string or null, got {value!r}")
            return None
        return value

    @staticmethod
    def _validate_str_list(value: Any, path: str, errors: List[str]) -> Tuple[str, ...]:
        if not isinstance(value, list):
            errors.append(f"{path}: expected list of strings, got {type(value).__name__}")
            return ()
        out: List[str] = []
        for idx, item in enumerate(value):
            if not isinstance(item, str) or not item.strip():
                errors.append(f"{path}[{idx}]: expected non-empty string, got {item!r}")
            else:
                out.append(item)
        return tuple(out)

    @classmethod
    def validate_and_build(
        cls,
        raw_data: Any,
        source: Union[str, Path] = "<memory>",
    ) -> Tuple[str, Dict[str, ModelPromptConfig]]:
        """Validate decoded JSON data and return (default_family, family_to_config_map)."""
        errors: List[str] = []
        if not isinstance(raw_data, dict):
            raise ConfigValidationError(source, [f"root: expected JSON object, got {type(raw_data).__name__}"])

        for req_key in sorted(cls.ROOT_REQUIRED_KEYS):
            if req_key not in raw_data:
                errors.append(f"root: missing required key '{req_key}'")
        for key in raw_data:
            if key not in cls.ROOT_ALLOWED_KEYS:
                errors.append(f"root: unknown key '{key}'")

        schema_version = raw_data.get("schema_version")
        if not isinstance(schema_version, str) or schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            errors.append(
                f"schema_version: expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}, got {schema_version!r}"
            )

        default_family = raw_data.get("default_family")
        if not isinstance(default_family, str) or not default_family.strip():
            errors.append(f"default_family: expected non-empty string, got {default_family!r}")

        raw_models = raw_data.get("models")
        if not isinstance(raw_models, dict) or not raw_models:
            errors.append("models: expected non-empty JSON object mapping family names to configurations")
            raise ConfigValidationError(source, errors)

        configs: Dict[str, ModelPromptConfig] = {}
        for family_name, entry in raw_models.items():
            prefix = f"models.{family_name}"
            if not isinstance(family_name, str) or not family_name.strip():
                errors.append(f"{prefix}: family key must be a non-empty string")
                continue
            if not isinstance(entry, dict):
                errors.append(f"{prefix}: expected JSON object, got {type(entry).__name__}")
                continue

            for req_key in sorted(cls.MODEL_REQUIRED_KEYS):
                if req_key not in entry:
                    errors.append(f"{prefix}: missing required key '{req_key}'")
            for key in entry:
                if key not in cls.MODEL_ALLOWED_KEYS:
                    errors.append(f"{prefix}: unknown key '{key}'")

            exact_models = cls._validate_str_list(entry.get("exact_models"), f"{prefix}.exact_models", errors)
            match_patterns = cls._validate_str_list(entry.get("match_patterns"), f"{prefix}.match_patterns", errors)
            model_types = cls._validate_str_list(entry.get("model_types"), f"{prefix}.model_types", errors)

            supports_system_role = entry.get("supports_system_role")
            if not isinstance(supports_system_role, bool):
                errors.append(f"{prefix}.supports_system_role: expected boolean, got {supports_system_role!r}")
                supports_system_role = True

            compact_prompt = entry.get("compact_prompt")
            if not isinstance(compact_prompt, bool):
                errors.append(f"{prefix}.compact_prompt: expected boolean, got {compact_prompt!r}")
                compact_prompt = False

            # Validate tokens block.
            raw_tokens = entry.get("tokens")
            if not isinstance(raw_tokens, dict):
                errors.append(f"{prefix}.tokens: expected JSON object, got {type(raw_tokens).__name__}")
                token_cfg = TokenConfig()
            else:
                for key in raw_tokens:
                    if key not in cls.TOKENS_ALLOWED_KEYS:
                        errors.append(f"{prefix}.tokens: unknown key '{key}'")
                bos_token = cls._validate_optional_nonempty_str(raw_tokens.get("bos_token"), f"{prefix}.tokens.bos_token", errors)
                eos_tokens = cls._validate_str_list(raw_tokens.get("eos_tokens", []), f"{prefix}.tokens.eos_tokens", errors)
                tool_open = cls._validate_optional_nonempty_str(raw_tokens.get("tool_call_open"), f"{prefix}.tokens.tool_call_open", errors)
                tool_close = cls._validate_optional_nonempty_str(raw_tokens.get("tool_call_close"), f"{prefix}.tokens.tool_call_close", errors)
                think_open = cls._validate_optional_nonempty_str(raw_tokens.get("think_open"), f"{prefix}.tokens.think_open", errors)
                think_close = cls._validate_optional_nonempty_str(raw_tokens.get("think_close"), f"{prefix}.tokens.think_close", errors)
                resp_open = cls._validate_optional_nonempty_str(raw_tokens.get("response_open"), f"{prefix}.tokens.response_open", errors)
                resp_close = cls._validate_optional_nonempty_str(raw_tokens.get("response_close"), f"{prefix}.tokens.response_close", errors)

                if bool(think_open) != bool(think_close):
                    errors.append(f"{prefix}.tokens: think_open and think_close must either both be set or both be null")
                if bool(resp_open) != bool(resp_close):
                    errors.append(f"{prefix}.tokens: response_open and response_close must either both be set or both be null")

                token_cfg = TokenConfig(
                    bos_token=bos_token,
                    eos_tokens=eos_tokens,
                    tool_call_open=tool_open,
                    tool_call_close=tool_close,
                    think_open=think_open,
                    think_close=think_close,
                    response_open=resp_open,
                    response_close=resp_close,
                )

            # Validate thinking block + cross-field consistency.
            raw_thinking = entry.get("thinking")
            if not isinstance(raw_thinking, dict):
                errors.append(f"{prefix}.thinking: expected JSON object, got {type(raw_thinking).__name__}")
                thinking_cfg = ThinkingConfig()
            else:
                for req_key in sorted(cls.THINKING_REQUIRED_KEYS):
                    if req_key not in raw_thinking:
                        errors.append(f"{prefix}.thinking: missing required key '{req_key}'")
                for key in raw_thinking:
                    if key not in cls.THINKING_ALLOWED_KEYS:
                        errors.append(f"{prefix}.thinking: unknown key '{key}'")

                t_supported = raw_thinking.get("supported")
                if not isinstance(t_supported, bool):
                    errors.append(f"{prefix}.thinking.supported: expected boolean, got {t_supported!r}")
                    t_supported = False

                t_mode = raw_thinking.get("mode")
                if not isinstance(t_mode, str) or t_mode not in VALID_THINKING_MODES:
                    errors.append(f"{prefix}.thinking.mode: expected one of {sorted(VALID_THINKING_MODES)}, got {t_mode!r}")
                    t_mode = "none"

                enable_tag = cls._validate_optional_nonempty_str(raw_thinking.get("enable_tag"), f"{prefix}.thinking.enable_tag", errors)
                disable_tag = cls._validate_optional_nonempty_str(raw_thinking.get("disable_tag"), f"{prefix}.thinking.disable_tag", errors)

                if t_supported and t_mode in ("none", "always_strip"):
                    errors.append(
                        f"{prefix}.thinking: supported=true requires a toggleable mode "
                        f"(kwarg_enable_thinking, kwarg_thinking, or system_tag), got '{t_mode}'"
                    )
                if not t_supported and t_mode in ("kwarg_enable_thinking", "kwarg_thinking", "system_tag"):
                    errors.append(
                        f"{prefix}.thinking: supported=false is incompatible with toggleable mode '{t_mode}'"
                    )
                if t_mode == "system_tag" and (not enable_tag or not disable_tag):
                    errors.append(
                        f"{prefix}.thinking: mode='system_tag' requires both enable_tag and disable_tag to be non-empty strings"
                    )

                thinking_cfg = ThinkingConfig(
                    supported=t_supported,
                    mode=t_mode,
                    enable_tag=enable_tag,
                    disable_tag=disable_tag,
                )

            # Validate tools block.
            raw_tools = entry.get("tools")
            if not isinstance(raw_tools, dict):
                errors.append(f"{prefix}.tools: expected JSON object, got {type(raw_tools).__name__}")
                tool_cfg = ToolConfig()
            else:
                for req_key in sorted(cls.TOOLS_REQUIRED_KEYS):
                    if req_key not in raw_tools:
                        errors.append(f"{prefix}.tools: missing required key '{req_key}'")
                for key in raw_tools:
                    if key not in cls.TOOLS_ALLOWED_KEYS:
                        errors.append(f"{prefix}.tools: unknown key '{key}'")

                tool_mode = raw_tools.get("mode")
                if not isinstance(tool_mode, str) or tool_mode not in VALID_TOOL_MODES:
                    errors.append(f"{prefix}.tools.mode: expected one of {sorted(VALID_TOOL_MODES)}, got {tool_mode!r}")
                    tool_mode = "react"

                kwarg_name = raw_tools.get("kwarg_name")
                if not isinstance(kwarg_name, str) or kwarg_name not in VALID_TOOL_KWARGS:
                    errors.append(f"{prefix}.tools.kwarg_name: expected one of {sorted(VALID_TOOL_KWARGS)}, got {kwarg_name!r}")
                    kwarg_name = "tools"

                parser_name = raw_tools.get("parser")
                if not isinstance(parser_name, str) or parser_name not in VALID_TOOL_PARSERS:
                    errors.append(f"{prefix}.tools.parser: expected one of {sorted(VALID_TOOL_PARSERS)}, got {parser_name!r}")
                    parser_name = "react"

                tool_cfg = ToolConfig(mode=tool_mode, kwarg_name=kwarg_name, parser=parser_name)

            # Validate optional generation_defaults block.
            add_special_with_tpl = False
            if "generation_defaults" in entry:
                raw_gen = entry.get("generation_defaults")
                if not isinstance(raw_gen, dict):
                    errors.append(f"{prefix}.generation_defaults: expected JSON object, got {type(raw_gen).__name__}")
                else:
                    for key in raw_gen:
                        if key not in cls.GEN_DEFAULTS_ALLOWED_KEYS:
                            errors.append(f"{prefix}.generation_defaults: unknown key '{key}'")
                    if "add_special_tokens_with_template" in raw_gen:
                        val = raw_gen["add_special_tokens_with_template"]
                        if not isinstance(val, bool):
                            errors.append(
                                f"{prefix}.generation_defaults.add_special_tokens_with_template: expected boolean, got {val!r}"
                            )
                        else:
                            add_special_with_tpl = val

            configs[family_name] = ModelPromptConfig(
                family=family_name,
                exact_models=tuple(m.strip().replace("\\", "/").lower() for m in exact_models),
                match_patterns=tuple(p.strip().lower() for p in match_patterns),
                model_types=tuple(m.strip().lower() for m in model_types),
                supports_system_role=supports_system_role,
                compact_prompt=compact_prompt,
                tokens=token_cfg,
                thinking=thinking_cfg,
                tools=tool_cfg,
                add_special_tokens_with_template=add_special_with_tpl,
            )

        # Cross-family uniqueness checks so no two families claim the same exact model, pattern, or model_type.
        seen_exact: Dict[str, str] = {}
        seen_patterns: Dict[str, str] = {}
        seen_types: Dict[str, str] = {}
        for fam, cfg in configs.items():
            for exact_id in cfg.exact_models:
                if exact_id in seen_exact:
                    errors.append(
                        f"models.{fam}.exact_models: duplicate exact model '{exact_id}' already claimed by '{seen_exact[exact_id]}'"
                    )
                else:
                    seen_exact[exact_id] = fam
            for pat in cfg.match_patterns:
                if pat in seen_patterns:
                    errors.append(
                        f"models.{fam}.match_patterns: duplicate pattern '{pat}' already claimed by '{seen_patterns[pat]}'"
                    )
                else:
                    seen_patterns[pat] = fam
            for mtype in cfg.model_types:
                if mtype in seen_types:
                    errors.append(
                        f"models.{fam}.model_types: duplicate model_type '{mtype}' already claimed by '{seen_types[mtype]}'"
                    )
                else:
                    seen_types[mtype] = fam

        if isinstance(default_family, str) and default_family not in configs:
            errors.append(f"default_family: '{default_family}' is not defined under 'models'")

        if errors:
            raise ConfigValidationError(source, errors)

        return str(default_family), configs


class PromptConfigRegistry:
    """Loads, validates, caches, and resolves ModelPromptConfig objects from a JSON file."""

    def __init__(
        self,
        configs: Dict[str, ModelPromptConfig],
        default_family: str = "generic",
        source_path: Optional[Path] = None,
    ):
        self._configs = dict(configs)
        self.default_family = default_family
        self.source_path = source_path

        # Build fast O(1) lookup tables for exact IDs and unique basenames.
        self._exact_index: Dict[str, ModelPromptConfig] = {}
        basename_hits: Dict[str, List[ModelPromptConfig]] = {}
        for cfg in self._configs.values():
            for exact_id in cfg.exact_models:
                self._exact_index[exact_id] = cfg
                bname = exact_id.rsplit("/", 1)[-1]
                basename_hits.setdefault(bname, [])
                if cfg not in basename_hits[bname]:
                    basename_hits[bname].append(cfg)
        self._unique_basename_index: Dict[str, ModelPromptConfig] = {
            bname: cfgs[0]
            for bname, cfgs in basename_hits.items()
            if len(cfgs) == 1
        }

    @classmethod
    def from_json_file(cls, config_path: Union[str, Path] = DEFAULT_CONFIG_PATH) -> "PromptConfigRegistry":
        """Load and strictly validate a JSON model configuration file."""
        path = Path(config_path)
        if not path.is_file():
            raise ConfigValidationError(path, [f"Configuration file not found: {path}"])
        try:
            raw_text = path.read_text(encoding="utf-8")
        except Exception as err:
            raise ConfigValidationError(path, [f"Unable to read file as UTF-8: {err}"]) from err
        try:
            raw_data = json.loads(raw_text)
        except json.JSONDecodeError as err:
            raise ConfigValidationError(
                path,
                [f"JSON syntax error at line {err.lineno}, column {err.colno}: {err.msg}"],
            ) from err

        default_family, configs = PromptConfigValidator.validate_and_build(raw_data, source=path)
        return cls(configs=configs, default_family=default_family, source_path=path)

    def get(self, family: str) -> ModelPromptConfig:
        """Retrieve a validated ModelPromptConfig by family name."""
        if family not in self._configs:
            raise KeyError(f"Unknown model family '{family}'. Available: {sorted(self._configs.keys())}")
        return self._configs[family]

    def list_families(self) -> List[str]:
        """Return sorted list of all registered model family identifiers."""
        return sorted(self._configs.keys())

    def _match_static_config(
        self,
        model_name_or_path: str,
        model_config: Any = None,
        backend: str = "huggingface",
    ) -> ModelPromptConfig:
        """Resolve a model config via exact_models -> longest match_pattern -> model_types -> default_family."""
        if backend == "gemini" and "gemini" in self._configs:
            return self._configs["gemini"]

        norm_name = (model_name_or_path or "").strip().replace("\\", "/").lower()
        basename = norm_name.rsplit("/", 1)[-1] if norm_name else ""
        model_type = str(getattr(model_config, "model_type", "") or "").strip().lower()

        # Tier 1: exact model ID or unique model basename match.
        if norm_name in self._exact_index:
            return self._exact_index[norm_name]
        if basename and basename in self._unique_basename_index:
            return self._unique_basename_index[basename]

        # Tier 2: longest matching pattern wins (more specific patterns automatically beat broader ones).
        pattern_matches: List[Tuple[int, str, ModelPromptConfig]] = []
        for cfg in self._configs.values():
            matched_pats = [pat for pat in cfg.match_patterns if pat in norm_name]
            if matched_pats:
                longest_len = max(len(pat) for pat in matched_pats)
                pattern_matches.append((longest_len, cfg.family, cfg))

        if pattern_matches:
            pattern_matches.sort(key=lambda item: (-item[0], item[1]))
            if len(pattern_matches) > 1 and pattern_matches[0][0] == pattern_matches[1][0]:
                logger.warning(
                    f"Model '{model_name_or_path}' matched multiple equally specific families "
                    f"('{pattern_matches[0][1]}' and '{pattern_matches[1][1]}'); "
                    f"add it to 'exact_models' in model_prompt_configs.json to disambiguate explicitly."
                )
            return pattern_matches[0][2]

        # Tier 3: transformers config.model_type fallback.
        if model_type:
            for cfg in self._configs.values():
                if model_type in cfg.model_types:
                    return cfg

        # Tier 4: default fallback family.
        return self._configs[self.default_family]

    @staticmethod
    def _refine_with_tokenizer_jinja(
        cfg: ModelPromptConfig,
        tokenizer: Any,
    ) -> ModelPromptConfig:
        """Refine a loaded ModelPromptConfig using runtime Jinja chat_template introspection."""
        if tokenizer is None:
            return cfg

        template = getattr(tokenizer, "chat_template", None)
        if isinstance(template, dict):
            template = template.get("default") or next((v for v in template.values() if isinstance(v, str)), "")

        if not isinstance(template, str) or not template.strip():
            thinking = cfg.thinking
            if thinking.mode in ("kwarg_enable_thinking", "kwarg_thinking"):
                thinking = ThinkingConfig(supported=False, mode="none")
            return cfg.with_overrides(
                thinking=thinking,
                tools=ToolConfig(mode="react", kwarg_name=cfg.tools.kwarg_name, parser="react"),
            )

        has_xml_tools = bool(re.search(r"\bxml_tools\b", template))
        has_tools = bool(re.search(r"\btools\b", template)) or has_xml_tools
        has_enable_thinking = bool(re.search(r"\benable_thinking\b", template))
        has_thinking_kwarg = bool(re.search(r"\bthinking\b", template)) and not has_enable_thinking

        tool_mode = cfg.tools.mode
        kwarg_name = cfg.tools.kwarg_name
        parser_name = cfg.tools.parser

        if tool_mode == "native" and not has_tools:
            tool_mode = "react"
            parser_name = "react"
        elif cfg.family == "smollm3":
            if has_xml_tools:
                kwarg_name = "xml_tools"
            elif has_tools:
                kwarg_name = "tools"
        elif cfg.family in ("falcon3", "generic") and has_tools:
            tool_mode = "native"
            kwarg_name = "xml_tools" if has_xml_tools else "tools"
            if "<|tool_call>call:" in template:
                parser_name = "gemma4_dsl"
            elif "[TOOL_CALLS]" in template:
                parser_name = "mistral_json"
            elif "<|tool_call|>" in template and "<|/tool_call|>" in template:
                parser_name = "phi4_json"
            elif "<|tool_call|>" in template:
                parser_name = "granite_json"
            elif "<tool_call>" in template:
                parser_name = "hermes_xml"
            elif "<|python_tag|>" in template:
                parser_name = "llama3_json"

        thinking_cfg = cfg.thinking
        if cfg.family in ("generic", "supra"):
            if has_enable_thinking:
                thinking_cfg = ThinkingConfig(supported=True, mode="kwarg_enable_thinking")
            elif has_thinking_kwarg and ("<think>" in template or "thought" in template):
                thinking_cfg = ThinkingConfig(supported=True, mode="kwarg_thinking")
        elif thinking_cfg.mode == "kwarg_enable_thinking" and not has_enable_thinking:
            thinking_cfg = ThinkingConfig(supported=False, mode="none")
        elif thinking_cfg.mode == "kwarg_thinking" and not has_thinking_kwarg:
            thinking_cfg = ThinkingConfig(supported=False, mode="none")

        supports_system = cfg.supports_system_role
        if "system role not supported" in template.lower():
            supports_system = False

        return cfg.with_overrides(
            supports_system_role=supports_system,
            thinking=thinking_cfg,
            tools=ToolConfig(mode=tool_mode, kwarg_name=kwarg_name, parser=parser_name),
        )

    def resolve(
        self,
        model_name_or_path: str,
        tokenizer: Any = None,
        model_config: Any = None,
        backend: str = "huggingface",
    ) -> ModelPromptConfig:
        """Resolve a validated ModelPromptConfig for a model name, config, and optional tokenizer."""
        matched = self._match_static_config(
            model_name_or_path=model_name_or_path,
            model_config=model_config,
            backend=backend,
        )
        if backend == "gemini":
            return matched
        return self._refine_with_tokenizer_jinja(matched, tokenizer)


_DEFAULT_REGISTRY_CACHE: Optional[PromptConfigRegistry] = None


def get_default_registry(force_reload: bool = False) -> PromptConfigRegistry:
    """Return the cached default PromptConfigRegistry loaded from model_prompt_configs.json."""
    global _DEFAULT_REGISTRY_CACHE
    if _DEFAULT_REGISTRY_CACHE is None or force_reload:
        _DEFAULT_REGISTRY_CACHE = PromptConfigRegistry.from_json_file(DEFAULT_CONFIG_PATH)
    return _DEFAULT_REGISTRY_CACHE


# ---------------------------------------------------------------------------
# Thinking strategy hierarchy
# ---------------------------------------------------------------------------


def strip_thinking_and_extract(
    raw_text: str,
    tokens: Optional[TokenConfig] = None,
) -> Tuple[str, str]:
    """Strip reasoning blocks and unwrap response tags using configured + standard delimiters.

    Returns:
        Tuple of ``(visible_text, thinking_text)``.
    """
    if not raw_text:
        return "", ""

    thinking_parts: List[str] = []
    cleaned = raw_text

    # 0. Custom configured think delimiters if non-standard.
    if tokens and tokens.think_open and tokens.think_close:
        custom_open = re.escape(tokens.think_open)
        custom_close = re.escape(tokens.think_close)
        if tokens.think_open.lower() not in ("<think>", "<|channel>thought"):
            for match in re.finditer(f"{custom_open}(.*?){custom_close}", cleaned, flags=re.DOTALL):
                part = match.group(1).strip()
                if part:
                    thinking_parts.append(part)
            cleaned = re.sub(f"{custom_open}.*?{custom_close}", "", cleaned, flags=re.DOTALL)
            close_m = None
            for m in re.finditer(custom_close, cleaned):
                close_m = m
            if close_m is not None:
                prefix = cleaned[: close_m.start()].strip()
                if prefix:
                    thinking_parts.append(prefix)
                cleaned = cleaned[close_m.end() :]
            unclosed_m = re.search(f"{custom_open}(.*)$", cleaned, flags=re.DOTALL)
            if unclosed_m:
                tail = unclosed_m.group(1).strip()
                if tail:
                    thinking_parts.append(tail)
                cleaned = cleaned[: unclosed_m.start()]

    # 1. Standard <think>...</think> or <thinking>...</thinking> blocks.
    for match in re.finditer(r"<think(?:ing)?>(.*?)</think(?:ing)?>", cleaned, flags=re.DOTALL | re.IGNORECASE):
        part = match.group(1).strip()
        if part:
            thinking_parts.append(part)
    cleaned = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)

    close_match = None
    for m in re.finditer(r"</think(?:ing)?>", cleaned, flags=re.IGNORECASE):
        close_match = m
    if close_match is not None:
        prefix_thought = cleaned[: close_match.start()].strip()
        if prefix_thought:
            thinking_parts.append(prefix_thought)
        cleaned = cleaned[close_match.end() :]

    unclosed_think = re.search(r"<think(?:ing)?>(.*)$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if unclosed_think:
        tail = unclosed_think.group(1).strip()
        if tail:
            thinking_parts.append(tail)
        cleaned = cleaned[: unclosed_think.start()]

    # 2. Gemma 4 reasoning channel: <|channel>thought\n...<channel|>
    for match in re.finditer(r"<\|channel>thought\b(.*?)<channel\|>", cleaned, flags=re.DOTALL | re.IGNORECASE):
        part = match.group(1).strip()
        if part:
            thinking_parts.append(part)
    cleaned = re.sub(r"<\|channel>thought\b.*?<channel\|>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)

    gemma_close = None
    for m in re.finditer(r"<channel\|>", cleaned, flags=re.IGNORECASE):
        gemma_close = m
    if gemma_close is not None:
        prefix_thought = cleaned[: gemma_close.start()].strip()
        if prefix_thought:
            thinking_parts.append(prefix_thought)
        cleaned = cleaned[gemma_close.end() :]

    unclosed_gemma = re.search(r"<\|channel>thought\b(.*)$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if unclosed_gemma:
        tail = unclosed_gemma.group(1).strip()
        if tail:
            thinking_parts.append(tail)
        cleaned = cleaned[: unclosed_gemma.start()]

    # 3. Response wrapper (for example IBM Granite 3.3 <response>...</response> or custom configured wrapper).
    if tokens and tokens.response_open and tokens.response_close:
        r_open = re.escape(tokens.response_open)
        r_close = re.escape(tokens.response_close)
        r_match = re.search(f"{r_open}(.*?){r_close}", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if r_match:
            cleaned = r_match.group(1)
        else:
            cleaned = re.sub(f"(?:{r_open}|{r_close})", "", cleaned, flags=re.IGNORECASE)
    else:
        resp_match = re.search(r"<response>(.*?)</response>", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if resp_match:
            cleaned = resp_match.group(1)
        else:
            cleaned = re.sub(r"</?response>", "", cleaned, flags=re.IGNORECASE)

    return cleaned.strip(), "\n\n".join(thinking_parts).strip()


class ThinkingStrategy(ABC):
    """Abstract strategy controlling how a model family toggles and strips thinking traces."""

    def __init__(self, thinking_config: ThinkingConfig, token_config: TokenConfig):
        self.thinking_config = thinking_config
        self.token_config = token_config

    def apply_to_messages(self, messages: List[Dict[str, Any]], enable_thinking: bool) -> List[Dict[str, Any]]:
        """Optionally transform messages (for example system tags) before chat-template rendering."""
        return messages

    def apply_to_template_kwargs(self, template_kwargs: Dict[str, Any], enable_thinking: bool) -> Dict[str, Any]:
        """Optionally attach thinking keyword arguments for tokenizer.apply_chat_template()."""
        return template_kwargs

    def extract(self, raw_text: str) -> Tuple[str, str]:
        """Strip thinking blocks and return (visible_text, thinking_text)."""
        return strip_thinking_and_extract(raw_text, tokens=self.token_config)


class NoThinkingStrategy(ThinkingStrategy):
    """No-op thinking control for models without a reasoning toggle."""


class AlwaysStripThinkingStrategy(ThinkingStrategy):
    """Strategy for reasoning-only models with no toggle whose <think> output must always be stripped."""


class KwargThinkingStrategy(ThinkingStrategy):
    """Strategy passing a boolean keyword argument ('enable_thinking' or 'thinking') to apply_chat_template."""

    def __init__(self, thinking_config: ThinkingConfig, token_config: TokenConfig, kwarg_name: str):
        super().__init__(thinking_config, token_config)
        self.kwarg_name = kwarg_name

    def apply_to_template_kwargs(self, template_kwargs: Dict[str, Any], enable_thinking: bool) -> Dict[str, Any]:
        updated = dict(template_kwargs)
        updated[self.kwarg_name] = bool(enable_thinking) and self.thinking_config.supported
        return updated


class SystemTagThinkingStrategy(ThinkingStrategy):
    """Strategy injecting enable/disable directives (for example /think vs /no_think) into the system message."""

    def apply_to_messages(self, messages: List[Dict[str, Any]], enable_thinking: bool) -> List[Dict[str, Any]]:
        effective = bool(enable_thinking) and self.thinking_config.supported
        tag = self.thinking_config.enable_tag if effective else self.thinking_config.disable_tag
        if not tag:
            return messages

        patterns_to_strip = [
            re.escape(t)
            for t in (self.thinking_config.enable_tag, self.thinking_config.disable_tag)
            if t
        ]
        strip_re = re.compile(r"\s*(?:" + "|".join(patterns_to_strip) + r")\b") if patterns_to_strip else None

        updated = copy.deepcopy(messages)
        for msg in updated:
            if msg.get("role") == "system":
                base = str(msg.get("content") or "")
                if strip_re is not None:
                    base = strip_re.sub("", base)
                base = base.strip()
                msg["content"] = f"{base}\n{tag}" if base else tag
                return updated
        updated.insert(0, {"role": "system", "content": tag})
        return updated


def build_thinking_strategy(thinking_cfg: ThinkingConfig, token_cfg: TokenConfig) -> ThinkingStrategy:
    """Factory creating the ThinkingStrategy matching a validated ThinkingConfig."""
    if thinking_cfg.mode == "kwarg_enable_thinking":
        return KwargThinkingStrategy(thinking_cfg, token_cfg, kwarg_name="enable_thinking")
    if thinking_cfg.mode == "kwarg_thinking":
        return KwargThinkingStrategy(thinking_cfg, token_cfg, kwarg_name="thinking")
    if thinking_cfg.mode == "system_tag":
        return SystemTagThinkingStrategy(thinking_cfg, token_cfg)
    if thinking_cfg.mode == "always_strip":
        return AlwaysStripThinkingStrategy(thinking_cfg, token_cfg)
    return NoThinkingStrategy(thinking_cfg, token_cfg)


# ---------------------------------------------------------------------------
# Tool schema normalization & polymorphic tool-call parser hierarchy
# ---------------------------------------------------------------------------


def _normalize_schema_types(obj: Any, uppercase: bool = False) -> Any:
    """Recursively normalize JSON Schema 'type' strings to lowercase (OpenAI/HF) or uppercase (Gemini)."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for key, val in obj.items():
            if key == "type" and isinstance(val, str):
                out[key] = val.upper() if uppercase else val.lower()
            else:
                out[key] = _normalize_schema_types(val, uppercase=uppercase)
        return out
    if isinstance(obj, list):
        return [_normalize_schema_types(item, uppercase=uppercase) for item in obj]
    return obj


def normalize_tools_for_hf(tool_declarations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert raw or Gemini-style tool declarations to OpenAI/Hugging Face JSON Schema format."""
    normalized: List[Dict[str, Any]] = []
    for raw in tool_declarations:
        if not isinstance(raw, dict):
            continue
        if raw.get("type") == "function" and isinstance(raw.get("function"), dict):
            fn_obj = copy.deepcopy(raw["function"])
        else:
            fn_obj = {
                "name": raw.get("name", ""),
                "description": raw.get("description", ""),
                "parameters": copy.deepcopy(raw.get("parameters", {"type": "object", "properties": {}})),
            }
        if not fn_obj.get("name"):
            continue
        fn_obj["parameters"] = _normalize_schema_types(
            fn_obj.get("parameters", {"type": "object", "properties": {}}),
            uppercase=False,
        )
        normalized.append({"type": "function", "function": fn_obj})
    return normalized


def normalize_tools_for_gemini(tool_declarations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert raw or OpenAI-style tool declarations to Google Gemini function_declarations format."""
    normalized: List[Dict[str, Any]] = []
    for raw in tool_declarations:
        if not isinstance(raw, dict):
            continue
        if raw.get("type") == "function" and isinstance(raw.get("function"), dict):
            fn_src = raw["function"]
        else:
            fn_src = raw
        name = fn_src.get("name", "")
        if not name:
            continue
        normalized.append({
            "name": name,
            "description": fn_src.get("description", ""),
            "parameters": _normalize_schema_types(
                copy.deepcopy(fn_src.get("parameters", {"type": "OBJECT", "properties": {}})),
                uppercase=True,
            ),
        })
    return normalized


def _extract_balanced_json(text: str, start_idx: int) -> Tuple[Optional[Any], int]:
    """Parse a JSON object or array starting at start_idx using json.JSONDecoder.raw_decode."""
    if start_idx < 0 or start_idx >= len(text):
        return None, start_idx
    decoder = json.JSONDecoder()
    try:
        obj, end_idx = decoder.raw_decode(text, start_idx)
        return obj, end_idx
    except Exception:
        return None, start_idx


def _coerce_tool_call_dict(
    payload: Any,
    known_tool_names: Optional[Iterable[str]] = None,
) -> List[ToolCall]:
    """Normalize a parsed JSON dict or list of dicts into ToolCall objects."""
    known_set = set(known_tool_names) if known_tool_names else None
    items = payload if isinstance(payload, list) else ([payload] if isinstance(payload, dict) else [])
    calls: List[ToolCall] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("function"), dict):
            fn = item["function"]
            name = str(fn.get("name", "")).strip()
            raw_args = fn.get("arguments", fn.get("parameters", {}))
            call_id = str(item.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        else:
            name = str(item.get("name", "")).strip()
            raw_args = item.get("arguments", item.get("parameters", {}))
            call_id = str(item.get("id") or f"call_{uuid.uuid4().hex[:8]}")

        if not name:
            continue
        if known_set is not None and name not in known_set:
            continue

        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
                args_dict = parsed_args if isinstance(parsed_args, dict) else {"query": raw_args}
            except Exception:
                args_dict = {"query": raw_args}
        elif isinstance(raw_args, dict):
            args_dict = dict(raw_args)
        else:
            args_dict = {}

        calls.append(ToolCall(name=name, arguments=args_dict, call_id=call_id))

    return calls


class ToolCallParser(ABC):
    """Abstract base class for parsing model-specific tool-call wire syntax."""

    @abstractmethod
    def parse(self, text: str, known_tools: Optional[Iterable[str]] = None) -> List[ToolCall]:
        """Extract ToolCall objects from model output text."""


class DelimitedJsonToolParser(ToolCallParser):
    """Parse JSON tool calls enclosed between configured open and close tags."""

    def __init__(self, open_tag: str, close_tag: str):
        self.open_tag = open_tag
        self.close_tag = close_tag
        self._pattern = re.compile(
            f"{re.escape(open_tag)}\\s*(.*?)\\s*{re.escape(close_tag)}",
            flags=re.DOTALL,
        )

    def parse(self, text: str, known_tools: Optional[Iterable[str]] = None) -> List[ToolCall]:
        calls: List[ToolCall] = []
        for match in self._pattern.finditer(text):
            inner = match.group(1).strip()
            if not inner:
                continue
            try:
                payload = json.loads(inner)
                calls.extend(_coerce_tool_call_dict(payload, known_tools))
                continue
            except Exception:
                pass
            starts = [idx for idx in (inner.find("{"), inner.find("[")) if idx != -1]
            if starts:
                obj, _ = _extract_balanced_json(inner, min(starts))
                if obj is not None:
                    calls.extend(_coerce_tool_call_dict(obj, known_tools))
        return calls


class PrefixedJsonToolParser(ToolCallParser):
    """Parse JSON object or array tool calls immediately following a prefix token."""

    def __init__(self, prefix_marker: str):
        self.prefix_marker = prefix_marker

    def parse(self, text: str, known_tools: Optional[Iterable[str]] = None) -> List[ToolCall]:
        calls: List[ToolCall] = []
        search_pos = 0
        while True:
            idx = text.find(self.prefix_marker, search_pos)
            if idx == -1:
                break
            after = idx + len(self.prefix_marker)
            while after < len(text) and text[after].isspace():
                after += 1
            if after < len(text) and text[after] in ("{", "["):
                obj, end_idx = _extract_balanced_json(text, after)
                if obj is not None:
                    calls.extend(_coerce_tool_call_dict(obj, known_tools))
                    search_pos = max(end_idx, after + 1)
                    continue
            search_pos = after + 1
        return calls


class Llama3ToolParser(ToolCallParser):
    """Parse Llama 3.1/3.2 <|python_tag|> prefixed JSON or bare JSON tool calls."""

    def __init__(self, prefix_marker: str = "<|python_tag|>"):
        self._prefixed = PrefixedJsonToolParser(prefix_marker)

    def parse(self, text: str, known_tools: Optional[Iterable[str]] = None) -> List[ToolCall]:
        found = self._prefixed.parse(text, known_tools)
        if found:
            return found

        guard_tools = set(known_tools) if known_tools else set(DEFAULT_KNOWN_TOOL_NAMES)
        stripped = text.strip()
        fence_match = re.search(r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", stripped, flags=re.DOTALL)
        candidate_str = fence_match.group(1).strip() if fence_match else stripped

        for idx, ch in enumerate(candidate_str):
            if ch in ("{", "["):
                obj, _ = _extract_balanced_json(candidate_str, idx)
                if obj is not None:
                    parsed = _coerce_tool_call_dict(obj, guard_tools)
                    if parsed:
                        return parsed
        return []


class Gemma4DslToolParser(ToolCallParser):
    """Parse Gemma 4 native <|tool_call>call:fn_name{key:value,...}<tool_call|> DSL syntax."""

    _PATTERN = re.compile(
        r"(?:<\|tool_call>)?\s*call:([A-Za-z_][A-Za-z0-9_]*)\s*\{(.*?)\}\s*(?:<tool_call\|>)?",
        flags=re.DOTALL,
    )

    @staticmethod
    def _parse_value(raw_val: str) -> Any:
        val = raw_val.strip()
        if not val:
            return ""
        if val.startswith('<|"|>') and val.endswith('<|"|>'):
            return val[5:-5]
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            try:
                return json.loads(val) if val.startswith('"') else val[1:-1]
            except Exception:
                return val[1:-1]
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low == "null":
            return None
        if re.fullmatch(r"-?\d+", val):
            return int(val)
        if re.fullmatch(r"-?\d+\.\d+", val):
            return float(val)
        return val

    @staticmethod
    def _split_top_level_commas(body: str) -> List[str]:
        parts: List[str] = []
        buf: List[str] = []
        in_quote: Optional[str] = None
        in_gemma_str = False
        depth = 0
        i = 0
        n = len(body)
        while i < n:
            if body[i : i + 5] == '<|"|>':
                in_gemma_str = not in_gemma_str
                buf.append('<|"|>')
                i += 5
                continue
            ch = body[i]
            if not in_gemma_str:
                if in_quote:
                    buf.append(ch)
                    if ch == "\\" and i + 1 < n:
                        buf.append(body[i + 1])
                        i += 2
                        continue
                    if ch == in_quote:
                        in_quote = None
                    i += 1
                    continue
                if ch in ('"', "'"):
                    in_quote = ch
                    buf.append(ch)
                    i += 1
                    continue
                if ch in ("{", "["):
                    depth += 1
                elif ch in ("}", "]"):
                    depth = max(0, depth - 1)
                elif ch == "," and depth == 0:
                    part = "".join(buf).strip()
                    if part:
                        parts.append(part)
                    buf = []
                    i += 1
                    continue
            buf.append(ch)
            i += 1
        tail = "".join(buf).strip()
        if tail:
            parts.append(tail)
        return parts

    def parse(self, text: str, known_tools: Optional[Iterable[str]] = None) -> List[ToolCall]:
        known_set = set(known_tools) if known_tools else None
        calls: List[ToolCall] = []
        for match in self._PATTERN.finditer(text):
            fn_name = match.group(1).strip()
            if known_set is not None and fn_name not in known_set:
                continue
            body = match.group(2).strip()
            args: Dict[str, Any] = {}
            if body:
                for pair in self._split_top_level_commas(body):
                    colon_idx = pair.find(":")
                    if colon_idx == -1:
                        continue
                    key = pair[:colon_idx].strip().strip('"').strip("'")
                    val = self._parse_value(pair[colon_idx + 1 :])
                    if key:
                        args[key] = val
            calls.append(ToolCall(name=fn_name, arguments=args))
        return calls


class ReActToolParser(ToolCallParser):
    """Parse classic ReAct Action: <name> / Action Input: <json> syntax."""

    def parse(self, text: str, known_tools: Optional[Iterable[str]] = None) -> List[ToolCall]:
        known_set = set(known_tools) if known_tools else None
        action_match = re.search(r"(?:\*\*)?Action(?:\*\*)?\s*:\s*`?([A-Za-z_][A-Za-z0-9_]*)`?", text)
        if not action_match:
            return []
        tool_name = action_match.group(1).strip()
        if known_set is not None and tool_name not in known_set:
            return []

        args_dict: Dict[str, Any] = {}
        after_action = text[action_match.end() :]
        input_match = re.search(r"(?:\*\*)?Action\s*Input(?:\*\*)?\s*:\s*", after_action, flags=re.IGNORECASE)
        if input_match:
            tail = after_action[input_match.end() :].strip()
            tail = re.sub(r"^```(?:json)?\s*", "", tail)
            brace_idx = tail.find("{")
            if brace_idx != -1:
                obj, _ = _extract_balanced_json(tail, brace_idx)
                if isinstance(obj, dict):
                    args_dict = obj
            if not args_dict:
                first_line = tail.splitlines()[0].strip().strip("`").strip('"').strip("'") if tail else ""
                if first_line and not first_line.startswith("{"):
                    args_dict = {"query": first_line}

        return [ToolCall(name=tool_name, arguments=args_dict)]


class CascadeToolParser(ToolCallParser):
    """Tries the model's primary ToolCallParser first, then falls back through secondary parsers."""

    def __init__(self, parsers: Sequence[ToolCallParser]):
        self.parsers = list(parsers)

    def parse(self, text: str, known_tools: Optional[Iterable[str]] = None) -> List[ToolCall]:
        for parser in self.parsers:
            parsed = parser.parse(text, known_tools)
            if parsed:
                return parsed
        return []


def build_tool_parser(tool_cfg: ToolConfig, token_cfg: TokenConfig) -> CascadeToolParser:
    """Factory assembling a CascadeToolParser prioritized for a model's ToolConfig and TokenConfig."""
    open_tok = token_cfg.tool_call_open
    close_tok = token_cfg.tool_call_close

    named_parsers: Dict[str, ToolCallParser] = {
        "hermes_xml": DelimitedJsonToolParser(
            open_tok if (tool_cfg.parser == "hermes_xml" and open_tok and close_tok) else "<tool_call>",
            close_tok if (tool_cfg.parser == "hermes_xml" and open_tok and close_tok) else "</tool_call>",
        ),
        "phi4_json": DelimitedJsonToolParser(
            open_tok if (tool_cfg.parser == "phi4_json" and open_tok and close_tok) else "<|tool_call|>",
            close_tok if (tool_cfg.parser == "phi4_json" and open_tok and close_tok) else "<|/tool_call|>",
        ),
        "granite_json": PrefixedJsonToolParser(
            open_tok if (tool_cfg.parser == "granite_json" and open_tok) else "<|tool_call|>"
        ),
        "mistral_json": PrefixedJsonToolParser(
            open_tok if (tool_cfg.parser == "mistral_json" and open_tok) else "[TOOL_CALLS]"
        ),
        "gemma4_dsl": Gemma4DslToolParser(),
        "llama3_json": Llama3ToolParser(
            open_tok if (tool_cfg.parser == "llama3_json" and open_tok) else "<|python_tag|>"
        ),
        "react": ReActToolParser(),
    }

    order: List[str] = []
    if tool_cfg.parser in named_parsers:
        order.append(tool_cfg.parser)
    for fallback_key in ("hermes_xml", "phi4_json", "granite_json", "mistral_json", "gemma4_dsl", "llama3_json", "react"):
        if fallback_key not in order:
            order.append(fallback_key)

    return CascadeToolParser([named_parsers[key] for key in order])


def _strip_special_control_tokens(text: str, token_cfg: Optional[TokenConfig] = None) -> str:
    """Remove leftover model-specific control tokens from visible text."""
    cleaned = re.sub(
        r"<\|(?:im_start|im_end|eot_id|eom_id|begin_of_text|end_of_text|start_header_id|end_header_id|"
        r"python_tag|end|endoftext|tool_call|/tool_call|tool|/tool|start_of_role|end_of_role|turn|channel)[^>]*>?",
        "",
        text,
    )
    cleaned = re.sub(r"<(?:turn|tool_call|channel|eos)\|>", "", cleaned)
    cleaned = cleaned.replace("<s>", "").replace("</s>", "")
    if token_cfg is not None:
        for tok in token_cfg.eos_tokens:
            if tok:
                cleaned = cleaned.replace(tok, "")
        if token_cfg.bos_token:
            cleaned = cleaned.replace(token_cfg.bos_token, "")
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Main object-oriented PromptDispatcher
# ---------------------------------------------------------------------------


class PromptDispatcher:
    """Object-oriented multi-model prompt dispatcher configured from a ModelPromptConfig.

    Instantiate directly with a custom ``ModelPromptConfig`` or resolve automatically from
    ``model_prompt_configs.json`` (or any user-edited JSON config) via
    ``PromptDispatcher.from_model(...)``.
    """

    def __init__(
        self,
        model_name_or_path: str,
        config: ModelPromptConfig,
        tokenizer: Any = None,
        backend: str = "huggingface",
    ):
        self.model_name_or_path = model_name_or_path
        self.config = config
        self.tokenizer = tokenizer
        self.backend = backend
        self.thinking_strategy: ThinkingStrategy = build_thinking_strategy(config.thinking, config.tokens)
        self.tool_parser: CascadeToolParser = build_tool_parser(config.tools, config.tokens)

    @property
    def profile(self) -> ModelPromptConfig:
        """Alias exposing the active ModelPromptConfig."""
        return self.config

    @classmethod
    def from_model(
        cls,
        model_name_or_path: str,
        tokenizer: Any = None,
        model_config: Any = None,
        backend: str = "huggingface",
        config_path: Optional[Union[str, Path]] = None,
        registry: Optional[PromptConfigRegistry] = None,
    ) -> "PromptDispatcher":
        """Create a PromptDispatcher by resolving a validated ModelPromptConfig from JSON."""
        active_registry = (
            registry
            if registry is not None
            else (
                PromptConfigRegistry.from_json_file(config_path)
                if config_path is not None
                else get_default_registry()
            )
        )
        resolved_cfg = active_registry.resolve(
            model_name_or_path=model_name_or_path,
            tokenizer=tokenizer,
            model_config=model_config,
            backend=backend,
        )
        return cls(
            model_name_or_path=model_name_or_path,
            config=resolved_cfg,
            tokenizer=tokenizer,
            backend=backend,
        )

    @staticmethod
    def model_supports_thinking(
        model_name_or_path: str,
        tokenizer: Any = None,
        model_config: Any = None,
        backend: str = "huggingface",
        config_path: Optional[Union[str, Path]] = None,
    ) -> bool:
        """Return True if the specified model supports toggling thinking mode on/off."""
        dispatcher = PromptDispatcher.from_model(
            model_name_or_path=model_name_or_path,
            tokenizer=tokenizer,
            model_config=model_config,
            backend=backend,
            config_path=config_path,
        )
        return bool(dispatcher.config.supports_thinking)

    def resolve_enable_thinking(
        self,
        requested: bool,
        model_name_override: Optional[str] = None,
        emit_warning: bool = True,
        debugger: Any = None,
    ) -> bool:
        """Validate requested enable_thinking against model capability, warning if unsupported."""
        if not requested:
            return False
        if self.config.supports_thinking:
            return True
        if emit_warning:
            display_name = model_name_override or self.model_name_or_path
            warn_msg = format_unsupported_thinking_warning(display_name)
            print(warn_msg, file=sys.stderr)
            logger.warning(warn_msg)
            if debugger is not None and hasattr(debugger, "log_settings"):
                try:
                    debugger.log_settings(f"WARNING: {warn_msg}")
                except Exception:
                    pass
        return False

    @staticmethod
    def normalize_tools_for_hf(tool_declarations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert tool declarations to OpenAI/Hugging Face lowercase JSON Schema format."""
        return normalize_tools_for_hf(tool_declarations)

    @staticmethod
    def normalize_tools_for_gemini(tool_declarations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert tool declarations to Gemini uppercase function_declarations format."""
        return normalize_tools_for_gemini(tool_declarations)

    def _prepare_messages_for_react(
        self,
        messages: List[Dict[str, Any]],
        hf_tools: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Convert canonical messages + tools into clean multi-turn ReAct messages."""
        tool_lines: List[str] = []
        for entry in hf_tools:
            fn = entry.get("function", {})
            name = fn.get("name", "")
            desc = fn.get("description", "")
            props = list((fn.get("parameters") or {}).get("properties", {}).keys())
            if self.config.compact_prompt:
                tool_lines.append(f"- {name}({', '.join(props)}): {desc[:120]}")
            else:
                tool_lines.append(f"- {name}: {desc} Arguments: {props}")

        react_instructions = (
            "\n\nAvailable tools:\n"
            + "\n".join(tool_lines)
            + "\n\nTo call a tool, respond strictly with:\n"
            "Action: <tool_name>\n"
            "Action Input: <valid_json_arguments>\n\n"
            "After receiving an Observation, inspect the returned candidates carefully and either call another tool or give your final answer."
        )

        converted: List[Dict[str, Any]] = []
        has_system = False
        for msg in messages:
            role = msg.get("role", "user")
            content = str(msg.get("content") or "")
            if role == "system":
                has_system = True
                converted.append({"role": "system", "content": content + react_instructions})
            elif role == "assistant" and msg.get("tool_calls"):
                tc_blocks: List[str] = []
                if content.strip():
                    tc_blocks.append(content.strip())
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    t_name = fn.get("name", "")
                    t_args = fn.get("arguments", {})
                    args_str = t_args if isinstance(t_args, str) else json.dumps(t_args, ensure_ascii=False)
                    tc_blocks.append(f"Action: {t_name}\nAction Input: {args_str}")
                converted.append({"role": "assistant", "content": "\n".join(tc_blocks)})
            elif role == "tool":
                t_name = msg.get("name", "tool")
                converted.append({"role": "user", "content": f"Observation ({t_name}):\n{content}"})
            else:
                converted.append({"role": role, "content": content})

        if not has_system:
            converted.insert(0, {"role": "system", "content": react_instructions.strip()})

        return self._merge_consecutive_same_role(converted)

    @staticmethod
    def _fold_system_into_user(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Fold system message(s) into the first user message for templates lacking system role."""
        sys_parts: List[str] = []
        rest: List[Dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") == "system":
                text = str(msg.get("content") or "").strip()
                if text:
                    sys_parts.append(text)
            else:
                rest.append(copy.deepcopy(msg))

        if not sys_parts:
            return rest

        prefix = "\n\n".join(sys_parts)
        for msg in rest:
            if msg.get("role") == "user":
                msg["content"] = f"{prefix}\n\n{msg.get('content', '')}".strip()
                return rest

        rest.insert(0, {"role": "user", "content": prefix})
        return rest

    @staticmethod
    def _merge_consecutive_same_role(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge consecutive user or assistant messages without tool_calls for strict Jinja templates."""
        merged: List[Dict[str, Any]] = []
        for msg in messages:
            if (
                merged
                and merged[-1].get("role") == msg.get("role")
                and msg.get("role") in ("user", "assistant")
                and not merged[-1].get("tool_calls")
                and not msg.get("tool_calls")
            ):
                prev_content = str(merged[-1].get("content") or "")
                next_content = str(msg.get("content") or "")
                merged[-1]["content"] = f"{prev_content}\n\n{next_content}".strip()
            else:
                merged.append(copy.deepcopy(msg))
        return merged

    def render_chat_prompt(
        self,
        messages: Sequence[Dict[str, Any]],
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        enable_thinking: bool = False,
    ) -> Tuple[str, bool]:
        """Render canonical messages and optional tools into a model-ready prompt string."""
        effective_thinking = bool(enable_thinking) and self.config.supports_thinking
        work_messages = [copy.deepcopy(m) for m in messages]

        hf_tools = normalize_tools_for_hf(tools) if tools else []
        use_native_tools = bool(hf_tools) and self.config.tool_mode == "native"

        if hf_tools and not use_native_tools:
            work_messages = self._prepare_messages_for_react(work_messages, hf_tools)

        work_messages = self.thinking_strategy.apply_to_messages(work_messages, effective_thinking)

        if not self.config.supports_system_role:
            work_messages = self._fold_system_into_user(work_messages)

        has_template = (
            self.tokenizer is not None
            and hasattr(self.tokenizer, "apply_chat_template")
            and bool(getattr(self.tokenizer, "chat_template", None))
        )
        if not has_template:
            return self._render_plain_fallback(work_messages), False

        template_kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if use_native_tools:
            template_kwargs[self.config.tools_kwarg_name] = hf_tools
        template_kwargs = self.thinking_strategy.apply_to_template_kwargs(template_kwargs, effective_thinking)

        def _try_render(msgs: List[Dict[str, Any]], kwargs: Dict[str, Any]) -> str:
            return self.tokenizer.apply_chat_template(msgs, **kwargs)

        try:
            return _try_render(work_messages, template_kwargs), True
        except TypeError:
            retry_kwargs: Dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if use_native_tools:
                retry_kwargs["tools"] = hf_tools
            try:
                return _try_render(work_messages, retry_kwargs), True
            except Exception:
                pass
        except Exception as err:
            err_lower = str(err).lower()
            if "system" in err_lower or "alternate" in err_lower or "role" in err_lower:
                folded = self._merge_consecutive_same_role(self._fold_system_into_user(work_messages))
                try:
                    return _try_render(folded, template_kwargs), True
                except Exception:
                    try:
                        return _try_render(folded, {"tokenize": False, "add_generation_prompt": True}), True
                    except Exception:
                        pass

        if use_native_tools:
            react_messages = self._prepare_messages_for_react(list(messages), hf_tools)
            react_messages = self.thinking_strategy.apply_to_messages(react_messages, effective_thinking)
            base_kwargs = self.thinking_strategy.apply_to_template_kwargs(
                {"tokenize": False, "add_generation_prompt": True},
                effective_thinking,
            )
            try:
                return _try_render(react_messages, base_kwargs), True
            except Exception:
                try:
                    folded = self._merge_consecutive_same_role(self._fold_system_into_user(react_messages))
                    return _try_render(folded, {"tokenize": False, "add_generation_prompt": True}), True
                except Exception:
                    pass

        return self._render_plain_fallback(work_messages), False

    @staticmethod
    def _render_plain_fallback(messages: Sequence[Dict[str, Any]]) -> str:
        """Fallback prompt formatting when a tokenizer defines no chat_template."""
        blocks: List[str] = []
        for msg in messages:
            role = str(msg.get("role", "user")).capitalize()
            content = str(msg.get("content") or "")
            blocks.append(f"{role}: {content}")
        blocks.append("Assistant:")
        return "\n\n".join(blocks)

    def tokenize_prompt(
        self,
        prompt: str,
        device: Any = None,
        used_chat_template: bool = True,
    ) -> Any:
        """Tokenize rendered prompt with add_special_tokens governed by ModelPromptConfig."""
        if self.tokenizer is None:
            raise RuntimeError("PromptDispatcher requires a tokenizer to tokenize prompts.")
        add_special = self.config.add_special_tokens_with_template if used_chat_template else True
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=add_special,
        )
        if device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(device)
        return inputs

    def get_stop_token_ids(self, model: Any = None) -> List[int]:
        """Collect deduplicated EOS and turn-ending token IDs configured for this model family."""
        stop_ids: List[int] = []

        def _add_id(val: Any) -> None:
            if isinstance(val, int) and val >= 0 and val not in stop_ids:
                stop_ids.append(val)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    _add_id(item)

        if model is not None and getattr(model, "generation_config", None) is not None:
            _add_id(getattr(model.generation_config, "eos_token_id", None))

        if self.tokenizer is not None:
            _add_id(getattr(self.tokenizer, "eos_token_id", None))
            unk_id = getattr(self.tokenizer, "unk_token_id", None)
            if hasattr(self.tokenizer, "convert_tokens_to_ids"):
                for tok in self.config.tokens.eos_tokens:
                    try:
                        tid = self.tokenizer.convert_tokens_to_ids(tok)
                    except Exception:
                        tid = None
                    if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                        _add_id(tid)

        return stop_ids

    def get_generation_kwargs(
        self,
        model: Any = None,
        max_new_tokens: int = 512,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """Build clean Hugging Face model.generate() keyword arguments."""
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
        }

        if temperature is not None and float(temperature) > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
        else:
            gen_kwargs["do_sample"] = False

        stop_ids = self.get_stop_token_ids(model=model)
        if len(stop_ids) == 1:
            gen_kwargs["eos_token_id"] = stop_ids[0]
        elif len(stop_ids) > 1:
            gen_kwargs["eos_token_id"] = stop_ids

        pad_id = None
        if self.tokenizer is not None:
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(self.tokenizer, "eos_token_id", None)
        if pad_id is None and stop_ids:
            pad_id = stop_ids[0]
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id

        return gen_kwargs

    def parse_output_text(
        self,
        raw_text: str,
        clean_text: Optional[str] = None,
        known_tool_names: Optional[Iterable[str]] = None,
    ) -> ParsedModelOutput:
        """Strip thinking traces and parse tool calls using configured strategy objects."""
        known_tools = list(known_tool_names) if known_tool_names is not None else list(DEFAULT_KNOWN_TOOL_NAMES)
        body_raw, thinking_text = self.thinking_strategy.extract(raw_text)
        tool_calls = self.tool_parser.parse(body_raw, known_tools)

        if clean_text is not None:
            visible_clean, clean_think = self.thinking_strategy.extract(clean_text)
            if not thinking_text and clean_think:
                thinking_text = clean_think
            visible_text = _strip_special_control_tokens(visible_clean, token_cfg=self.config.tokens)
        else:
            visible_text = _strip_special_control_tokens(body_raw, token_cfg=self.config.tokens)

        return ParsedModelOutput(
            raw_text=raw_text,
            visible_text=visible_text,
            thinking_text=thinking_text,
            tool_calls=tool_calls,
        )

    def decode_and_parse(
        self,
        generated_token_ids: Any,
        known_tool_names: Optional[Iterable[str]] = None,
    ) -> ParsedModelOutput:
        """Decode generated token IDs preserving delimiters for parsing and returning clean text."""
        if self.tokenizer is None:
            raise RuntimeError("PromptDispatcher requires a tokenizer to decode token IDs.")
        raw_text = self.tokenizer.decode(generated_token_ids, skip_special_tokens=False)
        clean_text = self.tokenizer.decode(generated_token_ids, skip_special_tokens=True)
        return self.parse_output_text(
            raw_text=raw_text,
            clean_text=clean_text,
            known_tool_names=known_tool_names,
        )

    def format_assistant_tool_call_message(self, parsed_output: ParsedModelOutput) -> Dict[str, Any]:
        """Build the assistant history message representing tool calls for the active tool_mode."""
        if self.config.tool_mode == "native" and parsed_output.tool_calls:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    }
                    for tc in parsed_output.tool_calls
                ],
            }
        if parsed_output.tool_calls:
            lines = [
                f"Action: {tc.name}\nAction Input: {json.dumps(tc.arguments, ensure_ascii=False)}"
                for tc in parsed_output.tool_calls
            ]
            return {"role": "assistant", "content": "\n".join(lines)}
        return {"role": "assistant", "content": parsed_output.visible_text}

    def format_tool_result_message(
        self,
        tool_name: str,
        tool_call_id: str,
        result_text: str,
    ) -> Dict[str, Any]:
        """Build the tool-result history message for the active tool_mode."""
        if self.config.tool_mode == "native":
            return {
                "role": "tool",
                "name": tool_name,
                "tool_call_id": tool_call_id,
                "content": result_text,
            }
        return {
            "role": "user",
            "content": f"Observation ({tool_name}):\n{result_text}",
        }
