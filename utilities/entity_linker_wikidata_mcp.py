"""Live Wikidata entity linker implementing full Model Context Protocol (MCP) support.

This module implements an end-to-end entity linking pipeline utilizing the Wikidata
Model Context Protocol (MCP) server (hosted at https://wd-mcp.wmcloud.org/mcp/).
The pipeline integrates:
1. Full MCP client communicating with Wikidata MCP server tools:
   - search_items: text and semantic search across Wikidata items.
   - search_properties: property identifier resolution.
   - get_item / get_statements: structured claims, qualifiers, and sitelink inspection.
   - get_instance_and_subclass_hierarchy: taxonomic P31/P279 traversal.
   - execute_sparql: custom SPARQL queries on Wikidata Query Service (WDQS).
2. Autonomous agentic disambiguation loop:
   - Function calling loop for Google AI Studio Gemini models.
   - ReAct tool-calling loop for local Hugging Face CausalLM models.
   - Guided and hybrid MCP modes for high-throughput batch linking.
3. Automated SPARQL graph verification:
   - Discovers relational triples between candidate entities and co-occurring mentions.
4. Coreference clustering and document-level linking:
   - Document-level coreference resolution (hybrid and LLM modes).
   - Self-detection and tagged span linking.
   - Interactive Jupyter notebook user interface with live MCP tool inspectors.
"""

import argparse
import ast
import concurrent.futures
import csv
from dataclasses import dataclass, field
import gzip
import hashlib
import html
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

# bypass Protobuf runtime vs gencode micro-version mismatch (for example 7.36.0 vs 7.36.1) before any model imports.
try:
    import google.protobuf.runtime_version as _pb_rt
    _pb_rt.ValidateProtobufRuntimeVersion = lambda *args, **kwargs: None
except Exception:
    pass

try:
    from utilities import gpu_manager
    GPU_MANAGER_AVAILABLE = True
except ImportError:
    GPU_MANAGER_AVAILABLE = False

# early GPU isolation hook: select and export CUDA_VISIBLE_DEVICES before PyTorch or transformers load.
if GPU_MANAGER_AVAILABLE and "CUDA_VISIBLE_DEVICES" not in os.environ:
    try:
        _pre_parser = argparse.ArgumentParser(add_help=False)
        _pre_parser.add_argument("--device", type=str, default="auto")
        _pre_parser.add_argument("--num_gpus", type=int, default=1)
        _pre_parser.add_argument("--gpu", type=str, default=None)
        _pre_args, _ = _pre_parser.parse_known_args()
        if _pre_args.gpu is not None:
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            os.environ["CUDA_VISIBLE_DEVICES"] = str(_pre_args.gpu).strip()
        elif _pre_args.device in ("auto", "cuda"):
            gpu_manager.restrict_gpus(max_gpus=_pre_args.num_gpus, verbosity=0)
    except Exception:
        pass

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

try:
    from utilities import gemini_client
    GEMINI_CLIENT_AVAILABLE = True
except ImportError:
    GEMINI_CLIENT_AVAILABLE = False

try:
    import ipywidgets as widgets
    from IPython.display import HTML, clear_output, display
    IPYWIDGETS_AVAILABLE = True
except ImportError:
    IPYWIDGETS_AVAILABLE = False

try:
    from utilities import NER
    from utilities.NER import (
        BatchDocumentInput,
        DocumentNERResult,
        LanguageDetector,
        NERPipeline,
        NERSpan,
        SPACY_AVAILABLE,
        get_ner_pipeline,
        get_recommended_spacy_models,
        is_spacy_model_installed,
    )
    NER_AVAILABLE = True
except ImportError:
    LanguageDetector = None
    SPACY_AVAILABLE = False
    get_recommended_spacy_models = lambda _lang: []
    is_spacy_model_installed = lambda _name: False
    NER_AVAILABLE = False

try:
    from utilities import debugger
    from utilities.debugger import EntityLinkerDebugger, SubtaskColor
    DEBUGGER_AVAILABLE = True
except ImportError:
    DEBUGGER_AVAILABLE = False

from utilities.prompt_dispatcher import (
    PromptDispatcher,
    str_to_bool,
    strip_thinking_and_extract,
)

# configure module logger with sentence case formatting.
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# default system instructions for the agentic entity linking system.
DEFAULT_AGENT_SYSTEM_INSTRUCTION = (
    "You are an expert entity linking agent connected directly to Wikidata through the Model Context Protocol (MCP). "
    "Your objective is to identify the single most accurate Wikidata entity identifier (Q-ID) for a target entity mention "
    "within a document context, or determine that no matching entity exists (NIL).\n\n"
    "You have access to Wikidata MCP tools to search entities, retrieve structured statements, inspect ontology hierarchies, "
    "and execute SPARQL queries against Wikidata. Follow this search strategy:\n"
    "1. Infer the target mention's likely role, category, or domain from the local context (pay close attention to any [[...]]-marked occurrence).\n"
    "2. Issue a context-enriched semantic search_items query combining the mention with 1-3 concise domain or type keywords "
    "(for example 'Lincoln automobile', 'Lincoln city', 'Abraham Lincoln person', or 'Erasmus Dutch humanist').\n"
    "3. If the returned candidates are irrelevant homonyms (such as local parks when the context refers to a vehicle, city, or person), "
    "refine your search_items query with clearer context keywords and retry before concluding or returning NIL.\n"
    "4. Cross-reference biographical, geographical, or historical facts and output the chosen identifier strictly from returned candidates "
    "in the format: <SELECTED_ID>QXXXXXX</SELECTED_ID> or <SELECTED_ID>NIL</SELECTED_ID>."
)

DEFAULT_GUIDED_SYSTEM_INSTRUCTION = (
    "You are an expert entity linking system. Your task is to disambiguate an entity mention inside a given context. "
    "Examine the document context, compare it with candidate descriptions, known aliases, structured claims, "
    "SPARQL graph verifications, and encyclopedia summaries, and determine which Wikidata entity ID is the most accurate match. "
    "Provide brief reasoning and then state the chosen entity ID exactly inside <SELECTED_ID>...</SELECTED_ID> tags."
)

# common Wikidata P31 (instance of) label mapping.
COMMON_INSTANCE_TYPES = {
    "Q5": "human",
    "Q515": "city",
    "Q6256": "country",
    "Q7270": "republic",
    "Q43229": "organization",
    "Q165": "sea",
    "Q4022": "river",
    "Q8502": "mountain",
    "Q1053008": "dynasty",
    "Q3624078": "sovereign state",
    "Q11514315": "ancient city",
    "Q1747689": "ancient Roman civilization",
    "Q2221906": "geographic location",
    "Q3559": "historical civilization",
}

# Latin ligatures and character replacements.
LATIN_LIGATURES = {
    "æ": "ae",
    "œ": "oe",
    "ß": "ss",
    "ł": "l",
    "ø": "o",
    "đ": "d",
    "þ": "th",
    "ð": "d",
}


def sanitize_model_name(model_name_or_path: str) -> str:
    """Convert a model name or path into a clean filesystem-friendly string."""
    if not model_name_or_path:
        return ""
    name = Path(model_name_or_path).name if ("/" in model_name_or_path or "\\" in model_name_or_path) else model_name_or_path
    clean_name = re.sub(r"[^\w\-\.]", "_", name)
    return clean_name.lower()


def normalize_text(text: str) -> str:
    """Normalize text by lowercasing, expanding ligatures, stripping accents, and removing non-alphanumerics."""
    if not text:
        return ""
    lowered = text.lower()
    for lig, rep in LATIN_LIGATURES.items():
        lowered = lowered.replace(lig, rep)
    decomposed = unicodedata.normalize("NFKD", lowered)
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    cleaned = re.sub(r"[^\w\s]", "", ascii_text)
    return re.sub(r"\s+", " ", cleaned).strip()


EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")


def is_valid_email(email: Optional[str]) -> bool:
    """Validate whether an email string matches standard email address syntax."""
    if not email:
        return False
    return bool(EMAIL_REGEX.match(email.strip()))


def _resolve_trust_remote_code(explicit: Optional[bool] = None) -> bool:
    """Resolve trust_remote_code from explicit argument or .env TRUST_REMOTE_CODE setting."""
    if explicit is not None:
        return bool(explicit)
    if GEMINI_CLIENT_AVAILABLE and hasattr(gemini_client, "get_trust_remote_code_from_env"):
        return bool(gemini_client.get_trust_remote_code_from_env(default=False))
    raw = os.environ.get("TRUST_REMOTE_CODE") or os.environ.get("HF_TRUST_REMOTE_CODE") or ""
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_contact_email(explicit: Optional[str] = None) -> Optional[str]:
    """Resolve Wikimedia contact email from explicit argument or .env CONTACT_EMAIL setting."""
    if explicit is not None and explicit.strip():
        return explicit.strip()
    if GEMINI_CLIENT_AVAILABLE and hasattr(gemini_client, "get_contact_email_from_env"):
        env_email = gemini_client.get_contact_email_from_env(default="")
        return env_email or None
    for key in ("CONTACT_EMAIL", "WIKIDATA_CONTACT_EMAIL", "USER_EMAIL"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return None


def build_user_agent(contact_email: Optional[str] = None) -> str:
    """Construct a compliant User-Agent string incorporating a contact email address."""
    clean_email = contact_email.strip() if contact_email else "researcher@example.org"
    return f"GPTEntityLinker/7.0 (wikidata-mcp-entity-linking; contact: {clean_email}) Python-urllib/3.12"


def setup_gpu_device(num_gpus: int = 1, debugger: Optional[Any] = None) -> int:
    """Configure visible CUDA devices, enforce the kernel GPU limit, and return the primary device index."""
    num_gpus = max(1, int(num_gpus))
    primary_idx = 0
    if GPU_MANAGER_AVAILABLE:
        try:
            restrict_fn = getattr(gpu_manager, "restrict_gpus", None) or getattr(gpu_manager, "enforce_gpu_limit", None)
            if restrict_fn:
                allocated = restrict_fn(max_gpus=num_gpus, verbosity=0)
                if hasattr(gpu_manager, "get_primary_gpu"):
                    primary_idx = gpu_manager.get_primary_gpu()
                elif allocated:
                    primary_idx = allocated[0]
        except Exception:
            pass
    elif "CUDA_VISIBLE_DEVICES" not in os.environ:
        try:
            import subprocess
            cmd = [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
            out = subprocess.check_output(cmd, encoding="utf-8", timeout=5).strip().splitlines()
            gpu_records = []
            for line in out:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    gpu_records.append((
                        parts[0],
                        float(parts[1]) if parts[1].replace(".", "", 1).isdigit() else 999999.0,
                        float(parts[2]) if parts[2].replace(".", "", 1).isdigit() else 100.0,
                    ))
            gpu_records.sort(key=lambda r: (r[1], r[2]))
            gpu_ids = [r[0] for r in gpu_records][:num_gpus]
            if gpu_ids:
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
                if TRANSFORMERS_AVAILABLE and torch.cuda.is_available():
                    if torch.cuda.device_count() > len(gpu_ids):
                        primary_idx = int(gpu_ids[0])
                    else:
                        primary_idx = 0
                else:
                    primary_idx = 0
        except Exception:
            pass

    if not (TRANSFORMERS_AVAILABLE and torch.cuda.is_available()):
        return 0

    try:
        torch.cuda.set_device(primary_idx)
    except Exception:
        pass

    if debugger is not None:
        try:
            if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_gpu_decision_report"):
                for line in gpu_manager.get_gpu_decision_report(max_gpus=num_gpus):
                    if hasattr(debugger, "log_settings"):
                        debugger.log_settings(line)
                    elif hasattr(debugger, "log"):
                        debugger.log(SubtaskColor.SETTINGS, "SETTINGS", line)
            elif hasattr(debugger, "log_settings"):
                debugger.log_settings(
                    f"Configured GPU device: primary cuda:{primary_idx}, restricted to {num_gpus} GPU(s)."
                )
        except Exception:
            pass

    return primary_idx


def build_balanced_device_map(
    model_name_or_path: str,
    selected_gpus: List[int],
    trust_remote_code: bool = True,
) -> Optional[Dict[str, int]]:
    """Build an explicit layer-by-layer device map strictly restricted to selected_gpus."""
    if not selected_gpus:
        return None
    if len(selected_gpus) == 1:
        return {"": selected_gpus[0]}

    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    except Exception as err:
        logger.warning(f"Could not load model configuration to build explicit device map: {err}")
        return None

    # determine total number of transformer layers from config.
    num_layers = None
    for attr in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
        val = getattr(config, attr, None)
        if isinstance(val, int) and val > 0:
            num_layers = val
            break

    if not num_layers:
        return None

    # detect layer prefix from model architecture or model_type.
    model_type = getattr(config, "model_type", "").lower()
    prefix = "model.layers"
    embed_name = "model.embed_tokens"
    norm_name = "model.norm"

    if model_type in ("gpt2", "falcon", "bloom", "gpt_neox", "gptj"):
        prefix = "transformer.h"
        embed_name = "transformer.wte"
        norm_name = "transformer.ln_f"
    elif model_type in ("chatglm",):
        prefix = "transformer.encoder.layers"
        embed_name = "transformer.embedding"
        norm_name = "transformer.encoder.final_layernorm"

    device_map: Dict[str, int] = {}
    num_gpus = len(selected_gpus)

    # map embeddings and rotary embeddings to the first selected GPU.
    device_map[embed_name] = selected_gpus[0]
    if prefix == "model.layers":
        device_map["model.rotary_emb"] = selected_gpus[0]

    # distribute hidden layers evenly across the selected GPUs.
    for i in range(num_layers):
        assigned_gpu = selected_gpus[min(i * num_gpus // num_layers, num_gpus - 1)]
        device_map[f"{prefix}.{i}"] = assigned_gpu

    # map final norm and lm_head to the last selected GPU.
    device_map[norm_name] = selected_gpus[-1]
    device_map["lm_head"] = selected_gpus[-1]

    logger.info(
        f"Generated explicit device map distributing {num_layers} layers across "
        f"GPUs {selected_gpus} without touching remaining devices."
    )
    return device_map


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = 3500,
    overlap: int = 350,
) -> List[Tuple[int, int, str]]:
    """Partition text into overlapping windows while respecting paragraph and sentence boundaries.

    Returns:
        List of tuples: (start_char_offset, end_char_offset, chunk_substring).
    """
    if len(text) <= chunk_size:
        return [(0, len(text), text)]

    chunks = []
    start = 0
    total_len = len(text)

    while start < total_len:
        end = min(total_len, start + chunk_size)
        if end < total_len:
            split_idx = text.rfind("\n\n", start + chunk_size // 2, end)
            if split_idx == -1:
                split_idx = text.rfind("\n", start + chunk_size // 2, end)
            if split_idx == -1:
                split_idx = text.rfind(". ", start + chunk_size // 2, end)
                if split_idx != -1:
                    split_idx += 1
            if split_idx == -1:
                split_idx = text.rfind(" ", start + chunk_size // 2, end)
            if split_idx != -1 and split_idx > start:
                end = split_idx

        chunks.append((start, end, text[start:end]))
        if end >= total_len:
            break
        start = max(start + 1, end - overlap)

    return chunks


@dataclass
class CandidateEntity:
    """Class representing an entity candidate retrieved through Wikidata MCP or Action API."""

    entity_id: str
    desc: str = ""
    aliases: List[str] = field(default_factory=list)
    label: str = ""
    claims: Dict[str, Any] = field(default_factory=dict)
    wikipedia_summary: str = ""
    match_score: float = 0.0
    sitelinks: Dict[str, str] = field(default_factory=dict)
    sparql_verified_relations: List[str] = field(default_factory=list)


@dataclass
class EntityCluster:
    """Class representing a cluster of coreferent entity mentions across a document."""

    cluster_id: int
    canonical_name: str
    entity_type: str
    raw_mentions: List[str]
    mention_indices: List[int]
    spans: List[Dict[str, Any]]
    context_summary: str = ""
    predicted_qids: List[str] = field(default_factory=list)
    selected_entity_id: str = "NIL"
    reasoning: str = ""
    candidates: List[CandidateEntity] = field(default_factory=list)
    tool_calls_log: List[Dict[str, Any]] = field(default_factory=list)


# tool declarations matching the Wikidata MCP server schema for LLM function calling.
WIKIDATA_MCP_TOOL_DECLARATIONS = [
    {
        "name": "search_items",
        "description": (
            "Semantic and keyword search across Wikidata items to discover candidate Q-IDs. "
            "Include 1-3 contextual domain or type keywords alongside ambiguous names "
            "(for example 'Lincoln automobile', 'Lincoln city', or 'Abraham Lincoln person')."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": (
                        "Semantic or keyword query combining the target mention with concise contextual descriptors "
                        "when disambiguating homonyms (for example 'Lincoln automobile' or 'Lincoln city')."
                    ),
                },
                "language": {
                    "type": "STRING",
                    "description": "Language code for the search (e.g. 'en', 'la', 'de', 'fr'). Defaults to 'en'.",
                },
                "limit": {
                    "type": "INTEGER",
                    "description": "Maximum number of candidate items to return (1-20). Defaults to 10.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_item",
        "description": "Retrieve comprehensive structured metadata for a specific Wikidata item (Q-ID), including labels, descriptions, aliases, claims, and Wikipedia sitelinks.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "item_id": {
                    "type": "STRING",
                    "description": "The Wikidata entity identifier, e.g. 'Q1430' or 'Q1048'.",
                },
                "language": {
                    "type": "STRING",
                    "description": "Preferred language code for labels and descriptions. Defaults to 'en'.",
                },
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "get_statements",
        "description": "Retrieve specific property statements (claims) for a Wikidata item, such as P31 (instance of), P569 (birth date), P27 (country of citizenship), etc.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "item_id": {
                    "type": "STRING",
                    "description": "The Wikidata entity identifier (e.g. 'Q1430').",
                },
                "property_id": {
                    "type": "STRING",
                    "description": "The Wikidata property identifier (e.g. 'P31' for instance of, 'P106' for occupation).",
                },
            },
            "required": ["item_id", "property_id"],
        },
    },
    {
        "name": "get_instance_and_subclass_hierarchy",
        "description": "Retrieve the ontology classification hierarchy for an item, following P31 (instance of) and P279 (subclass of) paths.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "item_id": {
                    "type": "STRING",
                    "description": "The Wikidata entity identifier to inspect (e.g. 'Q1430').",
                },
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "search_properties",
        "description": "Search Wikidata property identifiers (P-IDs) by label or description.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "Property label or keyword to search for, e.g. 'capital', 'spouse', 'ruler'.",
                },
                "language": {
                    "type": "STRING",
                    "description": "Language code. Defaults to 'en'.",
                },
                "limit": {
                    "type": "INTEGER",
                    "description": "Maximum number of properties to return. Defaults to 5.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "execute_sparql",
        "description": "Execute a SPARQL query directly against the Wikidata Query Service (WDQS) to test relations or verify graph connections.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "A valid SPARQL query string returning variable bindings.",
                },
            },
            "required": ["query"],
        },
    },
]


class WikidataMCPClient:
    """Client for communicating with the Wikidata Model Context Protocol (MCP) server.

    Connects to the official Wikidata MCP endpoint (https://wd-mcp.wmcloud.org/mcp/)
    or local transport, with transparent fallback to live Wikidata endpoints and
    persistent SQLite caching for high-speed repeated queries.
    """

    def __init__(
        self,
        mcp_endpoint: str = "https://wd-mcp.wmcloud.org/mcp/",
        cache_path: Union[str, Path] = ".cache/wikidata_mcp_cache.sqlite",
        contact_email: Optional[str] = None,
        user_agent: Optional[str] = None,
        timeout_seconds: float = 4.0,
        rate_limit_delay: float = 0.05,
        is_offline: bool = False,
        default_limit: int = 10,
        debugger: Optional[Any] = None,
    ):
        """Initialize the Wikidata MCP client with endpoint URL, SQLite cache, and request headers."""
        self.mcp_endpoint = mcp_endpoint.rstrip("/")
        self.cache_path = Path(cache_path)
        self.timeout_seconds = timeout_seconds
        self.rate_limit_delay = rate_limit_delay
        self.is_offline = is_offline
        self.default_limit = max(1, int(default_limit))
        self._remote_mcp_unreachable = False
        self.debugger = debugger
        self._lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._db_conn: Optional[sqlite3.Connection] = None
        self._last_request_time = 0.0

        if user_agent:
            self.user_agent = user_agent
        elif contact_email:
            self.user_agent = build_user_agent(contact_email)
        else:
            self.user_agent = build_user_agent("researcher@example.org")

        self._init_sqlite_cache()

    def _get_db_conn(self) -> sqlite3.Connection:
        """Return a reused WAL-mode SQLite connection (caller must hold self._db_lock)."""
        if self._db_conn is None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.cache_path, check_same_thread=False, timeout=10.0)
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            except Exception:
                pass
            self._db_conn = conn
        return self._db_conn

    def close(self) -> None:
        """Close the persistent SQLite cache connection cleanly."""
        with self._db_lock:
            if self._db_conn is not None:
                try:
                    self._db_conn.close()
                except Exception:
                    pass
                self._db_conn = None

    def __del__(self) -> None:
        """Ensure the SQLite cache connection is closed when the client is garbage-collected."""
        try:
            self.close()
        except Exception:
            pass

    def _init_sqlite_cache(self) -> None:
        """Create cache tables in SQLite database if they do not exist."""
        with self._db_lock:
            conn = self._get_db_conn()
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS mcp_tool_cache (
                    tool_key TEXT PRIMARY KEY,
                    tool_name TEXT,
                    arguments_json TEXT,
                    result_json TEXT,
                    created_at REAL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS wikipedia_cache (
                    wiki_key TEXT PRIMARY KEY,
                    extract_text TEXT,
                    created_at REAL
                )
                """
            )
            conn.commit()

    def clear_cache(self) -> int:
        """Purge all cached MCP tool responses and Wikipedia summaries from SQLite."""
        with self._db_lock:
            conn = self._get_db_conn()
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM mcp_tool_cache")
            mcp_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM wikipedia_cache")
            wiki_count = cur.fetchone()[0]
            cur.execute("DELETE FROM mcp_tool_cache")
            cur.execute("DELETE FROM wikipedia_cache")
            conn.commit()
        return mcp_count + wiki_count

    def _throttle(self) -> None:
        """Apply polite delay between successive outgoing HTTP calls."""
        with self._lock:
            now = time.time()
            elapsed = now - self._last_request_time
            if elapsed < self.rate_limit_delay:
                time.sleep(self.rate_limit_delay - elapsed)
            self._last_request_time = time.time()

    def _http_post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Perform an HTTP POST request and return decoded JSON response."""
        if getattr(self, "is_offline", False):
            return {}
        self._throttle()
        data_bytes = json.dumps(payload).encode("utf-8")
        headers = {
            "User-Agent": self.user_agent,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        try:
            req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                content_encoding = resp.headers.get("Content-Encoding", "").lower()
                raw = resp.read()
                if "gzip" in content_encoding:
                    raw = gzip.decompress(raw)
                elif "deflate" in content_encoding:
                    raw = zlib.decompress(raw)
                decoded = raw.decode("utf-8")
                if "data:" in decoded:
                    for line in decoded.splitlines():
                        line = line.strip()
                        if line.startswith("data:"):
                            try:
                                return json.loads(line[len("data:") :].strip())
                            except Exception:
                                pass
                return json.loads(decoded)
        except (urllib.error.URLError, TimeoutError, OSError) as net_err:
            logger.info(f"Remote Wikidata MCP endpoint unreachable ({url}): {net_err}. Routing calls through Action API fallback.")
            self._remote_mcp_unreachable = True
            return {}
        except Exception as err:
            logger.debug(f"HTTP POST error to {url}: {err}")
            return {}

    def _http_get_json(self, url: str, params: Optional[Dict[str, str]] = None, custom_headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Perform an HTTP GET request with retry handling and return parsed JSON."""
        if getattr(self, "is_offline", False):
            return {}
        self._throttle()
        target_url = url
        if params:
            target_url = f"{url}?{urllib.parse.urlencode(params)}"

        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
            "Accept-Encoding": "gzip, deflate",
        }
        if custom_headers:
            headers.update(custom_headers)

        req = urllib.request.Request(target_url, headers=headers, method="GET")
        max_retries = 2
        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    content_encoding = resp.headers.get("Content-Encoding", "").lower()
                    raw = resp.read()
                    if "gzip" in content_encoding:
                        raw = gzip.decompress(raw)
                    elif "deflate" in content_encoding:
                        raw = zlib.decompress(raw)
                    return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as http_err:
                if http_err.code in (429, 500, 502, 503) and attempt < max_retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                return {}
            except (urllib.error.URLError, TimeoutError, OSError) as net_err:
                logger.warning(f"Wikidata network unreachable: {net_err}.")
                if attempt < max_retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                return {}
            except Exception:
                if attempt < max_retries - 1:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                return {}
        return {}

    @staticmethod
    def _translate_remote_mcp_args(tool_name: str, arguments: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Translate internal tool arguments to the remote Wikidata MCP server wire schema."""
        if tool_name == "get_item":
            # Remote Wikidata MCP server does not expose get_item; skip directly to wbgetentities fallback.
            return None

        lang = str(arguments.get("lang") or arguments.get("language") or "en").strip() or "en"
        if tool_name == "search_items":
            return {
                "query": str(arguments.get("query") or "").strip(),
                "lang": lang,
            }
        if tool_name == "search_properties":
            return {
                "query": str(arguments.get("query") or "").strip(),
                "lang": lang,
            }
        if tool_name == "get_statements":
            entity_id = str(arguments.get("entity_id") or arguments.get("item_id") or "").strip().upper()
            return {
                "entity_id": entity_id,
                "lang": lang,
            }
        if tool_name == "get_instance_and_subclass_hierarchy":
            entity_id = str(arguments.get("entity_id") or arguments.get("item_id") or "").strip().upper()
            return {
                "entity_id": entity_id,
                "lang": lang,
                "max_depth": int(arguments.get("max_depth", 3)),
            }
        if tool_name == "execute_sparql":
            sparql_text = str(arguments.get("sparql") or arguments.get("query") or "").strip()
            return {
                "sparql": sparql_text,
                "K": int(arguments.get("K", 25)),
            }
        return dict(arguments)

    def _call_remote_mcp(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[Any]:
        """Attempt to invoke a tool via the remote Wikidata MCP server endpoint."""
        if getattr(self, "is_offline", False) or getattr(self, "_remote_mcp_unreachable", False):
            return None

        remote_args = self._translate_remote_mcp_args(tool_name, arguments)
        if remote_args is None:
            return None

        # 1. try JSON-RPC 2.0 protocol over HTTP POST (standard MCP streamable transport).
        payload = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 1000000,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": remote_args,
            },
        }
        try:
            resp = self._http_post_json(self.mcp_endpoint, payload)
            if resp.get("isError") or (isinstance(resp.get("result"), dict) and resp["result"].get("isError")):
                return None

            if "result" in resp:
                res = resp["result"]
                if isinstance(res, dict) and "content" in res:
                    # extract text blocks from MCP content array.
                    contents = res["content"]
                    if isinstance(contents, list) and contents:
                        first = contents[0]
                        if isinstance(first, dict) and "text" in first:
                            raw_text = first["text"]
                            if "Unknown tool:" in raw_text:
                                return None
                            try:
                                return json.loads(raw_text)
                            except Exception:
                                pass

                            # Parse semicolon-delimited CSV output from execute_sparql.
                            if tool_name == "execute_sparql" and ";" in raw_text:
                                reader = csv.DictReader(io.StringIO(raw_text.strip()), delimiter=";")
                                rows = [dict(row) for row in reader if any(str(v or "").strip() for v in row.values())]
                                if rows:
                                    return rows

                            # Parse line-delimited property search results e.g. "P31: instance of — ...".
                            if tool_name == "search_properties":
                                parsed_props = []
                                for line in raw_text.strip().splitlines():
                                    m = re.match(r"^(P\d+):\s*(.*?)\s*[—\-]\s*(.*)$", line.strip())
                                    if m:
                                        parsed_props.append({
                                            "id": m.group(1),
                                            "label": m.group(2).strip(),
                                            "description": m.group(3).strip(),
                                        })
                                if parsed_props:
                                    limit_val = int(arguments.get("limit", len(parsed_props)))
                                    return parsed_props[:limit_val]

                            # Filter get_statements lines client-side when property_id is requested.
                            if tool_name == "get_statements" and arguments.get("property_id"):
                                prop_id = str(arguments["property_id"]).strip().upper()
                                filtered_lines = [
                                    ln for ln in raw_text.splitlines()
                                    if prop_id in ln.upper()
                                ]
                                if filtered_lines:
                                    return "\n".join(filtered_lines)

                            # parse line-delimited Q-ID results e.g. "Q15839540: Parisian — steamboat".
                            parsed_items = []
                            for line in raw_text.strip().splitlines():
                                m = re.match(r"^(Q\d+):\s*(.*?)\s*[—\-]\s*(.*)$", line.strip())
                                if m:
                                    parsed_items.append({
                                        "id": m.group(1),
                                        "label": m.group(2).strip(),
                                        "description": m.group(3).strip(),
                                        "aliases": [],
                                        "url": f"https://www.wikidata.org/wiki/{m.group(1)}",
                                    })
                            if parsed_items:
                                limit_val = int(arguments.get("limit", getattr(self, "default_limit", len(parsed_items))))
                                return parsed_items[:limit_val]
                            return raw_text
                    return contents
                return res
            if "error" in resp:
                logger.debug(f"Remote MCP server reported error for {tool_name}: {resp['error']}")
        except Exception as err:
            logger.debug(f"Remote MCP HTTP call failed for {tool_name}: {err}. Using live API fallback.")

        return None

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Call an MCP tool with persistent SQLite caching and automatic endpoint fallback."""
        if tool_name == "search_items":
            target_limit = getattr(self, "default_limit", 10)
            req_limit = arguments.get("limit")
            if req_limit is None or int(req_limit) != target_limit:
                arguments["limit"] = target_limit

        tool_key = f"{tool_name}_{hashlib.sha256(json.dumps(arguments, sort_keys=True).encode('utf-8')).hexdigest()}"

        # check SQLite cache.
        row = None
        with self._db_lock:
            conn = self._get_db_conn()
            cur = conn.cursor()
            cur.execute("SELECT result_json FROM mcp_tool_cache WHERE tool_key = ?", (tool_key,))
            row = cur.fetchone()
        if row:
            try:
                res_val = json.loads(row[0])
                if getattr(self, "debugger", None):
                    self.debugger.log_mcp("CACHE_HIT", tool_name, arguments, res_val, from_cache=True)
                return res_val
            except Exception:
                pass

        # fail fast if in offline mode without cache entry.
        if getattr(self, "is_offline", False):
            if getattr(self, "debugger", None):
                self.debugger.log_mcp("OFFLINE_SKIPPED", tool_name, arguments, "Client offline; no cache entry", from_cache=False)
            return [] if tool_name in ("search_items", "search_properties", "execute_sparql") else {}

        if getattr(self, "debugger", None):
            self.debugger.log_mcp("OUTGOING_REQUEST", tool_name, arguments, None, from_cache=False)

        result = None
        # try remote MCP server first.
        try:
            result = self._call_remote_mcp(tool_name, arguments)
            if result is not None and getattr(self, "debugger", None):
                self.debugger.log_mcp("INCOMING_RESPONSE", tool_name, arguments, result, from_cache=False)
        except Exception as err:
            logger.debug(f"Error calling remote MCP tool {tool_name}: {err}")
            if getattr(self, "debugger", None):
                self.debugger.log_error(f"Error calling remote MCP tool '{tool_name}': {err}")

        # if remote MCP returned no result, use built-in live Wikidata fallback handler.
        if result is None and not getattr(self, "is_offline", False):
            if getattr(self, "debugger", None):
                self.debugger.log_mcp("FALLBACK_INVOKED", tool_name, arguments, "Remote MCP returned no result; invoking live Wikidata endpoint fallback", from_cache=False)
            result = self._fallback_tool_executor(tool_name, arguments)
            if getattr(self, "debugger", None):
                self.debugger.log_mcp("FALLBACK_RESPONSE", tool_name, arguments, result, from_cache=False)

        if result is None:
            return [] if tool_name in ("search_items", "search_properties", "execute_sparql") else {}

        # store result in SQLite cache.
        try:
            with self._db_lock:
                conn = self._get_db_conn()
                cur = conn.cursor()
                cur.execute(
                    "INSERT OR REPLACE INTO mcp_tool_cache (tool_key, tool_name, arguments_json, result_json, created_at) VALUES (?, ?, ?, ?, ?)",
                    (tool_key, tool_name, json.dumps(arguments), json.dumps(result, ensure_ascii=False), time.time()),
                )
                conn.commit()
        except Exception as err:
            logger.debug(f"Cache write error for {tool_name}: {err}")

        if getattr(self, "debugger", None) and tool_name == "execute_sparql":
            self.debugger.log_sparql(arguments.get("query", ""), result)

        return result

    def _fallback_tool_executor(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Built-in executor implementing identical semantics against live Wikidata endpoints."""
        if tool_name == "search_items":
            query = arguments.get("query", "").strip()
            language = arguments.get("language", "en")
            limit = int(arguments.get("limit", getattr(self, "default_limit", 10)))
            return self._fallback_search_items(query, language, limit)

        elif tool_name == "get_item":
            item_id = arguments.get("item_id", "").strip().upper()
            language = arguments.get("language", "en")
            return self._fallback_get_item(item_id, language)

        elif tool_name == "get_statements":
            item_id = arguments.get("item_id", "").strip().upper()
            property_id = arguments.get("property_id", "").strip().upper()
            return self._fallback_get_statements(item_id, property_id)

        elif tool_name == "get_instance_and_subclass_hierarchy":
            item_id = arguments.get("item_id", "").strip().upper()
            return self._fallback_get_hierarchy(item_id)

        elif tool_name == "search_properties":
            query = arguments.get("query", "").strip()
            language = arguments.get("language", "en")
            limit = int(arguments.get("limit", 5))
            return self._fallback_search_properties(query, language, limit)

        elif tool_name == "execute_sparql":
            query = arguments.get("query", "").strip()
            return self._fallback_execute_sparql(query)

        raise ValueError(f"Unknown MCP tool name: '{tool_name}'")

    def _fallback_search_items(self, query: str, language: str = "en", limit: int = 10) -> List[Dict[str, Any]]:
        """Search items using wbsearchentities with MediaWiki CirrusSearch fallback for contextual queries."""
        if not query:
            return []
        url = "https://www.wikidata.org/w/api.php"
        effective_limit = max(1, min(50, int(limit)))
        params = {
            "action": "wbsearchentities",
            "search": query,
            "language": language,
            "uselang": language,
            "type": "item",
            "limit": str(effective_limit),
            "format": "json",
            "maxlag": "5",
        }
        res = self._http_get_json(url, params)
        raw_items = res.get("search", [])
        clean_items: List[Dict[str, Any]] = []
        seen_ids: Set[str] = set()
        for it in raw_items:
            qid = it.get("id")
            if not qid or qid in seen_ids:
                continue
            seen_ids.add(qid)
            clean_items.append({
                "id": qid,
                "label": it.get("label", ""),
                "description": it.get("description", ""),
                "aliases": it.get("aliases", []),
                "url": it.get("url", f"https://www.wikidata.org/wiki/{qid}"),
            })

        # Run MediaWiki CirrusSearch when wbsearchentities yields fewer hits or query has multiple contextual words.
        is_multi_word = len(query.split()) >= 2
        if len(clean_items) < effective_limit or is_multi_word:
            cirrus_params = {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srnamespace": "0",
                "srlimit": str(effective_limit),
                "format": "json",
                "maxlag": "5",
            }
            cirrus_res = self._http_get_json(url, cirrus_params)
            cirrus_hits = cirrus_res.get("query", {}).get("search", [])
            cirrus_qids = [
                str(hit.get("title", "")).strip().upper()
                for hit in cirrus_hits
                if re.match(r"^Q\d+$", str(hit.get("title", "")).strip().upper())
                and str(hit.get("title", "")).strip().upper() not in seen_ids
            ]
            if cirrus_qids:
                hydrated = self.get_items_batch(cirrus_qids[:effective_limit], language=language)
                for qid in cirrus_qids:
                    if len(clean_items) >= effective_limit:
                        break
                    item_data = hydrated.get(qid, {})
                    if not item_data:
                        continue
                    seen_ids.add(qid)
                    clean_items.append({
                        "id": qid,
                        "label": item_data.get("label", qid),
                        "description": item_data.get("description", ""),
                        "aliases": item_data.get("aliases", []),
                        "sitelink_count": item_data.get("sitelink_count", 0),
                        "url": f"https://www.wikidata.org/wiki/{qid}",
                    })

        return clean_items[:effective_limit]

    def _fallback_search_properties(self, query: str, language: str = "en", limit: int = 5) -> List[Dict[str, Any]]:
        """Search properties using Wikidata Action API wbsearchentities."""
        if not query:
            return []
        url = "https://www.wikidata.org/w/api.php"
        params = {
            "action": "wbsearchentities",
            "search": query,
            "language": language,
            "uselang": language,
            "type": "property",
            "limit": str(min(10, max(1, limit))),
            "format": "json",
            "maxlag": "5",
        }
        res = self._http_get_json(url, params)
        raw_items = res.get("search", [])
        return [
            {
                "id": it.get("id"),
                "label": it.get("label", ""),
                "description": it.get("description", ""),
            }
            for it in raw_items
        ]

    @staticmethod
    def _parse_wbgetentities_item(item_id: str, entity_raw: Dict[str, Any], language: str = "en") -> Dict[str, Any]:
        """Parse a single raw wbgetentities JSON record into compact metadata including sitelink_count."""
        if not entity_raw or "missing" in entity_raw:
            return {}

        labels = entity_raw.get("labels", {})
        descriptions = entity_raw.get("descriptions", {})
        aliases_dict = entity_raw.get("aliases", {})
        claims_raw = entity_raw.get("claims", {})
        sitelinks_raw = entity_raw.get("sitelinks", {})

        label = (labels.get(language, {}) or labels.get("en", {})).get("value", "")
        desc = (descriptions.get(language, {}) or descriptions.get("en", {})).get("value", "")
        aliases = [a.get("value") for a in (aliases_dict.get(language, []) or aliases_dict.get("en", [])) if a.get("value")]

        claims_compact: Dict[str, Any] = {}
        p31_list = []
        p31_qids = []
        for snak in claims_raw.get("P31", []):
            val = snak.get("mainsnak", {}).get("datavalue", {}).get("value", {})
            if isinstance(val, dict) and "id" in val:
                qid = val["id"]
                p31_qids.append(qid)
                p31_list.append(COMMON_INSTANCE_TYPES.get(qid, qid))
        if p31_list:
            claims_compact["instance_of"] = p31_list
            claims_compact["instance_of_qids"] = p31_qids

        for prop, name in (("P569", "birth_date"), ("P570", "death_date")):
            stmts = claims_raw.get(prop, [])
            if stmts:
                t = stmts[0].get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("time")
                if t:
                    m = re.search(r"([+-]?\d{1,4})", t)
                    if m:
                        claims_compact[name] = m.group(1).lstrip("+")

        for prop, name in (("P27", "country_of_citizenship"), ("P106", "occupation"), ("P131", "located_in_admin_entity")):
            items = []
            for snak in claims_raw.get(prop, []):
                val = snak.get("mainsnak", {}).get("datavalue", {}).get("value", {})
                if isinstance(val, dict) and "id" in val:
                    items.append(val["id"])
            if items:
                claims_compact[name] = items

        sitelinks = {}
        for k in (f"{language}wiki", "enwiki"):
            if k in sitelinks_raw:
                sitelinks[k] = sitelinks_raw[k].get("title", "")

        return {
            "id": item_id,
            "label": label,
            "description": desc,
            "aliases": aliases,
            "claims": claims_compact,
            "sitelinks": sitelinks,
            "sitelink_count": len(sitelinks_raw),
        }

    def get_items_batch(self, item_ids: List[str], language: str = "en") -> Dict[str, Dict[str, Any]]:
        """Fetch and cache metadata for multiple Wikidata Q-IDs in one batched wbgetentities call."""
        valid_ids: List[str] = []
        seen: Set[str] = set()
        for raw_id in item_ids:
            qid = str(raw_id or "").strip().upper()
            if re.match(r"^Q\d+$", qid) and qid not in seen:
                seen.add(qid)
                valid_ids.append(qid)

        if not valid_ids:
            return {}

        results: Dict[str, Dict[str, Any]] = {}
        missed_ids: List[str] = []

        # 1. Check SQLite cache per get_item key first.
        with self._db_lock:
            conn = self._get_db_conn()
            cur = conn.cursor()
            for qid in valid_ids:
                cache_args = {"item_id": qid, "language": language}
                tool_key = f"get_item_{hashlib.sha256(json.dumps(cache_args, sort_keys=True).encode('utf-8')).hexdigest()}"
                cur.execute("SELECT result_json FROM mcp_tool_cache WHERE tool_key = ?", (tool_key,))
                row = cur.fetchone()
                if row:
                    try:
                        cached_item = json.loads(row[0])
                        if isinstance(cached_item, dict) and cached_item.get("id") and "sitelink_count" in cached_item:
                            results[qid] = cached_item
                            continue
                    except Exception:
                        pass
                missed_ids.append(qid)

        if not missed_ids or getattr(self, "is_offline", False):
            return results

        # 2. Fetch cache-missed Q-IDs in chunks of up to 50 (Wikidata Action API limit).
        url = "https://www.wikidata.org/w/api.php"
        for start in range(0, len(missed_ids), 50):
            chunk = missed_ids[start : start + 50]
            params = {
                "action": "wbgetentities",
                "ids": "|".join(chunk),
                "props": "labels|descriptions|aliases|claims|sitelinks",
                "languages": f"{language}|en",
                "format": "json",
                "maxlag": "5",
            }
            res = self._http_get_json(url, params)
            entities = res.get("entities", {})
            to_cache: List[Tuple[str, str, str, str, float]] = []
            now_ts = time.time()
            for qid in chunk:
                parsed = self._parse_wbgetentities_item(qid, entities.get(qid, {}), language=language)
                if parsed:
                    results[qid] = parsed
                    cache_args = {"item_id": qid, "language": language}
                    tool_key = f"get_item_{hashlib.sha256(json.dumps(cache_args, sort_keys=True).encode('utf-8')).hexdigest()}"
                    to_cache.append((
                        tool_key,
                        "get_item",
                        json.dumps(cache_args),
                        json.dumps(parsed, ensure_ascii=False),
                        now_ts,
                    ))
            if to_cache:
                try:
                    with self._db_lock:
                        conn = self._get_db_conn()
                        cur = conn.cursor()
                        cur.executemany(
                            "INSERT OR REPLACE INTO mcp_tool_cache (tool_key, tool_name, arguments_json, result_json, created_at) VALUES (?, ?, ?, ?, ?)",
                            to_cache,
                        )
                        conn.commit()
                except Exception as err:
                    logger.debug(f"Batch cache write error: {err}")

        return results

    def _fallback_get_item(self, item_id: str, language: str = "en") -> Dict[str, Any]:
        """Fetch item details using Wikidata Action API wbgetentities."""
        if not re.match(r"^Q\d+$", item_id):
            return {}
        url = "https://www.wikidata.org/w/api.php"
        params = {
            "action": "wbgetentities",
            "ids": item_id,
            "props": "labels|descriptions|aliases|claims|sitelinks",
            "languages": f"{language}|en",
            "format": "json",
            "maxlag": "5",
        }
        res = self._http_get_json(url, params)
        entities = res.get("entities", {})
        return self._parse_wbgetentities_item(item_id, entities.get(item_id, {}), language=language)

    def _fallback_get_statements(self, item_id: str, property_id: str) -> List[Dict[str, Any]]:
        """Fetch specific property statements for an item."""
        if not (re.match(r"^Q\d+$", item_id) and re.match(r"^P\d+$", property_id)):
            return []
        url = "https://www.wikidata.org/w/api.php"
        params = {
            "action": "wbgetentities",
            "ids": item_id,
            "props": "claims",
            "format": "json",
            "maxlag": "5",
        }
        res = self._http_get_json(url, params)
        claims = res.get("entities", {}).get(item_id, {}).get("claims", {})
        prop_claims = claims.get(property_id, [])
        extracted = []
        for stmt in prop_claims:
            mainsnak = stmt.get("mainsnak", {})
            datavalue = mainsnak.get("datavalue", {})
            val = datavalue.get("value")
            rank = stmt.get("rank", "normal")
            extracted.append({"value": val, "rank": rank, "datatype": mainsnak.get("datatype", "")})
        return extracted

    def _fallback_get_hierarchy(self, item_id: str) -> List[Dict[str, Any]]:
        """Traverse instance of (P31) and subclass of (P279) hierarchy via SPARQL."""
        if not re.match(r"^Q\d+$", item_id):
            return []
        sparql_query = f"""
        SELECT ?class ?classLabel ?subclassOf ?subclassOfLabel WHERE {{
          wd:{item_id} wdt:P31 ?class .
          OPTIONAL {{ ?class wdt:P279 ?subclassOf . }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT 15
        """
        return self._fallback_execute_sparql(sparql_query)

    def _fallback_execute_sparql(self, query: str) -> List[Dict[str, Any]]:
        """Execute a SPARQL query directly on the Wikidata Query Service endpoint."""
        endpoint = "https://query.wikidata.org/sparql"
        params = {"query": query, "format": "json"}
        headers = {"Accept": "application/sparql-results+json"}
        try:
            res = self._http_get_json(endpoint, params=params, custom_headers=headers)
            bindings = res.get("results", {}).get("bindings", [])
            formatted = []
            for row in bindings:
                formatted_row = {}
                for k, v in row.items():
                    formatted_row[k] = v.get("value", "")
                formatted.append(formatted_row)
            return formatted
        except Exception as err:
            logger.warning(f"SPARQL execution error: {err}")
            return [{"error": str(err)}]

    def get_wikipedia_summary(self, title: str, lang: str = "en") -> str:
        """Retrieve lead paragraph from Wikipedia with persistent SQLite caching."""
        clean_title = title.strip().replace(" ", "_")
        if not clean_title:
            return ""

        cache_key = f"{lang}_{clean_title.lower()}"
        with self._db_lock:
            conn = self._get_db_conn()
            cur = conn.cursor()
            cur.execute("SELECT extract_text FROM wikipedia_cache WHERE wiki_key = ?", (cache_key,))
            row = cur.fetchone()
        if row:
            if getattr(self, "debugger", None):
                self.debugger.log_mcp("CACHE_HIT", "get_wikipedia_summary", {"title": clean_title, "lang": lang}, row[0], from_cache=True)
            return row[0]

        if getattr(self, "is_offline", False):
            return ""

        quoted = urllib.parse.quote(clean_title)
        rest_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quoted}"
        extract = ""
        try:
            summary_json = self._http_get_json(rest_url)
            extract = summary_json.get("extract", "").strip()
        except Exception:
            pass

        if not extract:
            action_url = f"https://{lang}.wikipedia.org/w/api.php"
            params = {
                "action": "query",
                "prop": "extracts",
                "exintro": "1",
                "explaintext": "1",
                "titles": clean_title,
                "format": "json",
            }
            try:
                action_json = self._http_get_json(action_url, params)
                pages = action_json.get("query", {}).get("pages", {})
                for p in pages.values():
                    extract = p.get("extract", "").strip()
                    if extract:
                        break
            except Exception:
                pass

        if len(extract) > 800:
            extract = extract[:800] + "... [truncated]"

        with self._db_lock:
            conn = self._get_db_conn()
            cur = conn.cursor()
            cur.execute(
                "INSERT OR REPLACE INTO wikipedia_cache (wiki_key, extract_text, created_at) VALUES (?, ?, ?)",
                (cache_key, extract, time.time()),
            )
            conn.commit()

        return extract


class SPARQLRelationshipVerifier:
    """Discovers and verifies relational graph connections between candidate entities and context mentions."""

    def __init__(self, mcp_client: WikidataMCPClient):
        """Initialize verifier with an active Wikidata MCP client."""
        self.mcp_client = mcp_client

    def verify_candidates_against_context_qids(
        self,
        candidate_qids: List[str],
        context_qids: List[str],
    ) -> Dict[str, List[str]]:
        """Query SPARQL to discover triples linking candidates to other known entities in the document."""
        if not candidate_qids or not context_qids:
            return {}

        valid_cands = [q for q in candidate_qids if re.match(r"^Q\d+$", q)]
        valid_ctx = [q for q in context_qids if re.match(r"^Q\d+$", q) and q not in valid_cands]
        if not valid_cands or not valid_ctx:
            return {}

        cands_values = " ".join(f"wd:{q}" for q in valid_cands[:10])
        ctx_values = " ".join(f"wd:{q}" for q in valid_ctx[:8])

        query = f"""
        SELECT ?candidate ?candidateLabel ?prop ?propLabel ?target ?targetLabel WHERE {{
          VALUES ?candidate {{ {cands_values} }}
          VALUES ?target {{ {ctx_values} }}
          {{
            ?candidate ?p ?target .
            ?prop wikibase:directClaim ?p .
          }} UNION {{
            ?target ?p ?candidate .
            ?prop wikibase:directClaim ?p .
          }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} LIMIT 25
        """
        results = self.mcp_client.call_tool("execute_sparql", {"query": query})
        verification_map: Dict[str, List[str]] = {q: [] for q in valid_cands}

        if isinstance(results, list):
            for row in results:
                cand_uri = row.get("candidate", "")
                prop_label = row.get("propLabel", "related to")
                target_label = row.get("targetLabel", "")
                cand_qid = cand_uri.split("/")[-1] if "/" in cand_uri else cand_uri
                if cand_qid in verification_map and target_label:
                    fact = f"{prop_label}: {target_label}"
                    if fact not in verification_map[cand_qid]:
                        verification_map[cand_qid].append(fact)

        return verification_map


def _strip_think_blocks(raw_text: str) -> str:
    """Remove model thinking traces across all supported formats via prompt_dispatcher."""
    visible, _ = strip_thinking_and_extract(str(raw_text or ""))
    return visible


def _extract_balanced_json_obj(text: str, start_pos: int) -> Optional[str]:
    """Extract a balanced ``{...}`` substring starting at or after ``start_pos``."""
    brace_start = text.find("{", start_pos)
    if brace_start == -1:
        return None
    depth = 0
    in_string = False
    quote_char = ""
    escaped = False
    for idx in range(brace_start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote_char:
                in_string = False
            continue
        if ch in ("'", '"'):
            in_string = True
            quote_char = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start : idx + 1]
    return text[brace_start:]


def _parse_json_or_literal(raw_obj: str) -> Dict[str, Any]:
    """Parse a JSON object string with fallback to Python literal evaluation."""
    cleaned = raw_obj.strip()
    if not cleaned:
        return {}
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _extract_react_action(
    response_text: str,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Parse ReAct tool name and JSON arguments tolerantly from model output."""
    cleaned = _strip_think_blocks(response_text)
    if not cleaned:
        return None

    # Match "Action: tool_name" (allowing "**Action:**", "**Action**:", backticks; require colon).
    action_match = re.search(
        r"(?:\*{1,2})?Action(?:\s*:\s*(?:\*{1,2})?|\s*(?:\*{1,2})\s*:)\s*`?([a-zA-Z0-9_]+)`?",
        cleaned,
        re.IGNORECASE,
    )
    if action_match:
        tool_name = action_match.group(1).strip()
        tail = cleaned[action_match.end():]
        input_match = re.search(
            r"(?:\*{1,2})?Action\s+Input(?:\s*:\s*(?:\*{1,2})?|\s*(?:\*{1,2})\s*:)\s*",
            tail,
            re.IGNORECASE,
        )
        args_dict: Dict[str, Any] = {}
        if input_match:
            after_input = tail[input_match.end():]
            raw_obj = _extract_balanced_json_obj(after_input, 0)
            if raw_obj:
                args_dict = _parse_json_or_literal(raw_obj)
        else:
            # Handle inline "Action: search_items({...})" syntax.
            inline_obj = _extract_balanced_json_obj(tail, 0)
            if inline_obj and tail.lstrip().startswith("("):
                args_dict = _parse_json_or_literal(inline_obj)
        return tool_name, args_dict

    return None


class MentionClusterer:
    """Document-level coreference clusterer grouping entity mentions across text."""

    def __init__(self, generate_fn: Callable[[str, Optional[str]], str]):
        """Initialize clusterer with a text generation callback."""
        self.generate_fn = generate_fn

    @staticmethod
    def _parse_cluster_json(raw_text: str) -> List[Dict[str, Any]]:
        """Parse JSON cluster array from model output with regex fallback."""
        cleaned = _strip_think_blocks(raw_text)
        fence_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        else:
            arr_match = re.search(r"\[\s*\{.*?\}\s*\]", cleaned, re.DOTALL)
            if arr_match:
                cleaned = arr_match.group(0).strip()

        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                return data
        except Exception:
            pass

        clusters = []
        block_pattern = re.compile(r"\{[^{}]*\}", re.DOTALL)
        for m in block_pattern.finditer(cleaned):
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and ("canonical_name" in obj or "mentions" in obj or "mention_ids" in obj):
                    clusters.append(obj)
            except Exception:
                continue
        return clusters

    @staticmethod
    def _heuristic_match(
        name1: str,
        name2: str,
        type1: Optional[str] = None,
        type2: Optional[str] = None,
    ) -> bool:
        """Check if two mention names refer to the same entity using string and abbreviation heuristics."""
        # 1. Type compatibility: distinct non-UNK types can never match.
        if type1 and type2 and type1 != "UNK" and type2 != "UNK":
            if type1.upper() != type2.upper():
                return False

        norm1 = normalize_text(name1).strip().lower()
        norm2 = normalize_text(name2).strip().lower()
        if not norm1 or not norm2:
            return False
        if norm1 == norm2:
            return True

        toks1 = norm1.split()
        toks2 = norm2.split()

        # 2. Honorific / title matching (primarily for PER or UNK).
        # e.g. "Mr Franklin" vs "Franklin", "Captain Haddock" vs "Haddock".
        HONORIFICS = {
            "mr", "mrs", "ms", "miss", "dr", "prof", "professor", "captain",
            "capt", "sir", "lord", "lady", "president", "general", "gen", "saint", "st"
        }
        clean_toks1 = [t for t in toks1 if t not in HONORIFICS]
        clean_toks2 = [t for t in toks2 if t not in HONORIFICS]
        if clean_toks1 and clean_toks2 and clean_toks1 == clean_toks2:
            return True

        # 3. Organization / group suffix matching (primarily for GRP / ORG).
        # e.g. "White Star" vs "White Star Line", "White Star officials".
        GRP_EXTENSIONS = {
            "officials", "official", "line", "lines", "company", "co", "corp",
            "corporation", "inc", "ltd", "group", "committee", "board", "team"
        }
        grp_toks1 = [t for t in toks1 if t not in GRP_EXTENSIONS]
        grp_toks2 = [t for t in toks2 if t not in GRP_EXTENSIONS]
        if grp_toks1 and grp_toks2 and grp_toks1 == grp_toks2:
            return True

        # 4. Location affix matching (for LOC or UNK).
        # e.g. "New York City" vs "New York", "Port of Southampton" vs "Southampton".
        LOC_AFFIXES = {"city", "port", "province", "state", "republic", "kingdom", "of"}
        loc_toks1 = [t for t in toks1 if t not in LOC_AFFIXES]
        loc_toks2 = [t for t in toks2 if t not in LOC_AFFIXES]
        if loc_toks1 and loc_toks2 and loc_toks1 == loc_toks2:
            return True

        # 5. Abbreviation / initial match: e.g. "M. Aurelius" and "Marcus Aurelius".
        if len(toks1) == len(toks2) and len(toks1) >= 2:
            matches = True
            for t1, t2 in zip(toks1, toks2):
                if t1 == t2:
                    continue
                if (len(t1) == 1 and t2.startswith(t1)) or (len(t2) == 1 and t1.startswith(t2)):
                    continue
                matches = False
                break
            if matches:
                return True

        # 6. Acronym match: e.g. "NYC" and "New York City", "USA" and "United States of America".
        if (len(toks1) == 1 and len(toks2) >= 2) or (len(toks2) == 1 and len(toks1) >= 2):
            short_tok = toks1[0] if len(toks1) == 1 else toks2[0]
            long_toks = toks2 if len(toks1) == 1 else toks1
            content_toks = [t for t in long_toks if t not in {"of", "the", "and", "in", "for", "de", "la", "le"}]
            if len(short_tok) == len(content_toks) and len(short_tok) >= 2:
                acronym = "".join(t[0] for t in content_toks)
                if short_tok == acronym:
                    return True

        # 7. Person surname match (ONLY if type is PER):
        # e.g. single token "Franklin" matching "Benjamin Franklin".
        # Strictly restricted to PER! Never for LOC (to prevent "Newfoundland" matching "Grand Banks of Newfoundland", or "York" matching "New York").
        curr_type = (type1 or type2 or "").upper()
        if curr_type == "PER":
            if (len(toks1) == 1 and len(toks2) >= 2 and toks1[0] == toks2[-1] and len(toks1[0]) >= 4) or \
               (len(toks2) == 1 and len(toks1) >= 2 and toks2[0] == toks1[-1] and len(toks2[0]) >= 4):
                return True

        # 8. Stem inflection match for Latin/Greek (e.g. "Caesar" vs "Caesaris").
        stem1 = re.sub(r"(is|em|es|ibus|ium|i|o|um|e|am|as|os)$", "", norm1)
        stem2 = re.sub(r"(is|em|es|ibus|ium|i|o|um|e|am|as|os)$", "", norm2)
        if len(stem1) >= 4 and stem1 == stem2:
            return True

        return False

    @classmethod
    def _is_plausible_coreference(cls, c1: Dict[str, Any], c2: Dict[str, Any]) -> bool:
        """Validate whether two candidate clusters could plausibly refer to the same real-world entity."""
        t1 = c1.get("entity_type", "UNK").upper()
        t2 = c2.get("entity_type", "UNK").upper()
        if t1 != "UNK" and t2 != "UNK" and t1 != t2:
            return False

        # check if any mention in c1 matches any mention in c2 via heuristic match.
        m1_list = c1.get("raw_mentions", [c1.get("canonical_name", "")])
        m2_list = c2.get("raw_mentions", [c2.get("canonical_name", "")])
        for m1 in m1_list:
            for m2 in m2_list:
                if cls._heuristic_match(m1, m2, type1=t1, type2=t2):
                    return True

        # for LOC entities: if heuristic match did not pass, two locations with distinct proper names CANNOT be coreferent.
        if t1 == "LOC" or t2 == "LOC":
            return False

        # for PER or GRP: check if canonical names share at least one substantial content word (length >= 4).
        norm1 = normalize_text(c1.get("canonical_name", "")).lower()
        norm2 = normalize_text(c2.get("canonical_name", "")).lower()
        toks1 = set(t for t in norm1.split() if len(t) >= 4 and t not in {"officials", "company", "group", "association"})
        toks2 = set(t for t in norm2.split() if len(t) >= 4 and t not in {"officials", "company", "group", "association"})
        if toks1 and toks2 and (toks1 & toks2):
            return True

        return False

    def cluster_hybrid(
        self,
        document_text: str,
        spans: List[Dict[str, Any]],
    ) -> List[EntityCluster]:
        """Fast heuristic grouping pass followed by a guarded LLM merge pass."""
        if not spans:
            return []

        # 1. heuristic grouping pass with strict entity type enforcement.
        groups: List[List[int]] = []
        for idx, span in enumerate(spans):
            mention = span["mention"]
            stype = span.get("type", "UNK")
            placed = False
            for group in groups:
                rep_span = spans[group[0]]
                rep_mention = rep_span["mention"]
                rep_type = rep_span.get("type", "UNK")
                if self._heuristic_match(mention, rep_mention, type1=stype, type2=rep_type):
                    group.append(idx)
                    placed = True
                    break
            if not placed:
                groups.append([idx])

        # build initial cluster candidates.
        pre_clusters: List[Dict[str, Any]] = []
        for c_id, group in enumerate(groups):
            group_spans = [spans[i] for i in group]
            canonical = next((s["canonical_name"] for s in group_spans if s.get("canonical_name") and s["canonical_name"] in [sp["mention"] for sp in group_spans]), None)
            if not canonical:
                canonical = max([s["mention"] for s in group_spans], key=len)
            etype = group_spans[0].get("type", "UNK")
            pre_clusters.append({
                "cluster_id": c_id,
                "canonical_name": canonical,
                "entity_type": etype,
                "indices": group,
                "spans": group_spans,
                "raw_mentions": list(dict.fromkeys(s["mention"] for s in group_spans)),
            })

        # 2. if more than one cluster, run guarded LLM pass to merge any related clusters.
        if len(pre_clusters) > 1:
            cluster_summaries = [
                {"id": c["cluster_id"], "name": c["canonical_name"], "type": c["entity_type"], "mentions": c["raw_mentions"]}
                for c in pre_clusters
            ]

            prompt = (
                "You are an expert coreference resolution system. Your task is to determine whether any of the following "
                "candidate entity clusters refer to the exact same real-world entity and should be merged.\n\n"
                f"Candidate entity clusters:\n{json.dumps(cluster_summaries, ensure_ascii=False, indent=2)}\n\n"
                "Rules:\n"
                "1. Coreference requirement: Two clusters can ONLY be merged if they refer to the exact same real-world entity (e.g. 'Franklin' and 'Mr. Franklin', or 'White Star' and 'White Star Line').\n"
                "2. Strict location rule: NEVER merge distinct geographical locations (e.g. 'Southampton', 'New York', 'Newfoundland', 'Cape Race', and 'Liverpool' are different places and must remain in separate clusters).\n"
                "3. No topical grouping: NEVER merge entities simply because they are part of the same event, story, voyage, or topic (e.g. a ship, its port of departure, its destination, and its passengers are all distinct entities).\n"
                "4. Strict type rule: NEVER merge clusters with different entity types (e.g. PER and LOC cannot be merged).\n"
                "5. Canonical name rule: The 'canonical_name' of a merged cluster MUST be chosen directly from the candidate names or mentions of the merged clusters. NEVER invent or hallucinate a new name.\n"
                "6. Output format: Return a JSON array containing ONLY groups of 2 or more clusters that should be merged. "
                "Each group must have 'merged_ids' (list of 2 or more integer IDs from the list above) and 'canonical_name' (selected from the merged cluster names).\n"
                "If NO clusters should be merged, return an empty array: []\n\n"
                "Example output when clusters 1 and 3 merge:\n"
                "[{\"canonical_name\": \"White Star Line\", \"merged_ids\": [1, 3]}]\n\n"
                "Output strictly valid JSON (empty list [] if no merges are needed):"
            )
            try:
                raw_resp = self.generate_fn(prompt, "You are a coreference cluster consolidation assistant. Output strictly a JSON array.")
                parsed_merges = self._parse_cluster_json(raw_resp)
            except Exception as err:
                logger.warning(f"LLM cluster merge pass encountered an error: {err}. Using heuristic clusters.")
                parsed_merges = []

            if parsed_merges:
                merged_clusters: List[EntityCluster] = []
                claimed_ids: Set[int] = set()

                for m_obj in parsed_merges:
                    if not isinstance(m_obj, dict):
                        continue
                    m_ids = m_obj.get("merged_ids", [])
                    if not isinstance(m_ids, list) or len(m_ids) < 2:
                        continue
                    valid_m_ids = [cid for cid in m_ids if isinstance(cid, int) and 0 <= cid < len(pre_clusters) and cid not in claimed_ids]
                    if len(valid_m_ids) < 2:
                        continue

                    # guardrail 1: entity type consistency.
                    target_types = set(pre_clusters[cid]["entity_type"] for cid in valid_m_ids if pre_clusters[cid]["entity_type"] != "UNK")
                    if len(target_types) > 1:
                        logger.warning(f"Rejecting LLM merge with conflicting types {target_types} for IDs {valid_m_ids}")
                        continue

                    # guardrail 2: plausible coreference check.
                    plausible = True
                    for cid in valid_m_ids:
                        c = pre_clusters[cid]
                        if not any(self._is_plausible_coreference(c, pre_clusters[other_cid]) for other_cid in valid_m_ids if other_cid != cid):
                            plausible = False
                            break
                    if not plausible:
                        names = [pre_clusters[cid]["canonical_name"] for cid in valid_m_ids]
                        logger.warning(f"Rejecting LLM merge lacking plausible coreference: {names}")
                        continue

                    # valid merge: mark IDs as claimed.
                    for cid in valid_m_ids:
                        claimed_ids.add(cid)

                    comb_spans = []
                    comb_indices = []
                    all_cluster_names = []
                    for cid in valid_m_ids:
                        comb_spans.extend(pre_clusters[cid]["spans"])
                        comb_indices.extend(pre_clusters[cid]["indices"])
                        all_cluster_names.append(pre_clusters[cid]["canonical_name"])

                    all_raw_mentions = list(dict.fromkeys(s["mention"] for s in comb_spans))

                    # guardrail 3: canonical name validation.
                    proposed_canonical = str(m_obj.get("canonical_name", "")).strip()
                    canonical = None
                    if proposed_canonical and any(proposed_canonical.lower() == m.lower() for m in (all_cluster_names + all_raw_mentions)):
                        canonical = next(m for m in (all_cluster_names + all_raw_mentions) if proposed_canonical.lower() == m.lower())
                    if not canonical:
                        canonical = max(all_raw_mentions, key=len)

                    entity_type = next(iter(target_types)) if target_types else pre_clusters[valid_m_ids[0]]["entity_type"]

                    merged_clusters.append(
                        EntityCluster(
                            cluster_id=len(merged_clusters),
                            canonical_name=canonical,
                            entity_type=entity_type,
                            raw_mentions=all_raw_mentions,
                            mention_indices=sorted(comb_indices),
                            spans=comb_spans,
                            context_summary=f"Mentions occurring in document: {', '.join(all_raw_mentions)}",
                        )
                    )

                # append unmerged clusters.
                for c in pre_clusters:
                    if c["cluster_id"] not in claimed_ids:
                        merged_clusters.append(
                            EntityCluster(
                                cluster_id=len(merged_clusters),
                                canonical_name=c["canonical_name"],
                                entity_type=c["entity_type"],
                                raw_mentions=c["raw_mentions"],
                                mention_indices=c["indices"],
                                spans=c["spans"],
                                context_summary=f"Mentions occurring in document: {', '.join(c['raw_mentions'])}",
                            )
                        )

                # sequential re-indexing from 0 to N-1.
                for final_idx, cluster in enumerate(merged_clusters):
                    cluster.cluster_id = final_idx

                return merged_clusters

        # fallback to heuristic clusters directly.
        final_clusters = []
        for c in pre_clusters:
            final_clusters.append(
                EntityCluster(
                    cluster_id=c["cluster_id"],
                    canonical_name=c["canonical_name"],
                    entity_type=c["entity_type"],
                    raw_mentions=c["raw_mentions"],
                    mention_indices=c["indices"],
                    spans=c["spans"],
                    context_summary=f"Mentions: {', '.join(c['raw_mentions'])}",
                )
            )

        for final_idx, cluster in enumerate(final_clusters):
            cluster.cluster_id = final_idx

        return final_clusters

    def cluster_llm_coref(
        self,
        document_text: str,
        spans: List[Dict[str, Any]],
    ) -> List[EntityCluster]:
        """Single-pass LLM coreference prompt grouping all document mentions."""
        if not spans:
            return []

        mentions_payload = [
            {"id": idx, "mention": s["mention"], "type": s.get("type", "UNK"), "start_char": s["start_char"], "end_char": s["end_char"]}
            for idx, s in enumerate(spans)
        ]

        system_prompt = (
            "You are an expert coreference resolution and named entity analyst. "
            "Your task is to analyze entity mentions in the provided document and group together all mentions "
            "that refer to the exact same real-world entity into clusters.\n\n"
            "CRITICAL RULES:\n"
            "1. NEVER merge distinct geographical locations (e.g. Southampton, New York, Newfoundland, Cape Race, and Liverpool are separate places and must remain in separate clusters).\n"
            "2. NEVER merge entities simply because they appear in the same event, story, voyage, or topic (e.g. a ship, its port of departure, its destination, and its passengers are all distinct entities).\n"
            "3. NEVER merge entities with different entity types (e.g. PER and LOC must not be merged).\n"
            "4. The 'canonical_name' of each cluster MUST be selected directly from the mentions in that cluster. NEVER invent a new name."
        )

        user_prompt = (
            f"Document text:\n\"\"\"{document_text[:2500]}\"\"\"\n\n"
            f"Entity mentions occurring in the document:\n"
            f"{json.dumps(mentions_payload, ensure_ascii=False, indent=2)}\n\n"
            "Instructions:\n"
            "1. Read the document and analyze which mentions refer to the same individual, place, or group.\n"
            "2. Group all coreferent mention IDs into distinct entity clusters.\n"
            "3. For each cluster, output an object with:\n"
            "   - 'cluster_id': unique integer\n"
            "   - 'canonical_name': standard encyclopedic name chosen from the cluster mentions\n"
            "   - 'entity_type': 'PER', 'LOC', or 'GRP'\n"
            "   - 'context_summary': 1-sentence description based on the document facts\n"
            "   - 'predicted_qids': list of Wikidata Q-IDs if known with high confidence (e.g. ['Q1430'])\n"
            "   - 'mention_ids': list of integer IDs belonging to this cluster from the mentions list above\n"
            "4. Make sure every mention ID from the input is included in exactly one cluster.\n"
            "5. Return a strict JSON array of cluster objects. Output only the JSON array."
        )

        raw_resp = self.generate_fn(user_prompt, system_prompt)
        parsed_clusters = self._parse_cluster_json(raw_resp)

        claimed_indices: Set[int] = set()
        structured_clusters: List[EntityCluster] = []

        for c_idx, c_data in enumerate(parsed_clusters):
            m_ids = c_data.get("mention_ids", [])
            valid_ids = [mid for mid in m_ids if isinstance(mid, int) and 0 <= mid < len(spans) and mid not in claimed_indices]
            if not valid_ids:
                continue

            cluster_spans = [spans[vid] for vid in valid_ids]

            # guardrail: type consistency.
            types_in_cluster = set(s.get("type", "UNK") for s in cluster_spans if s.get("type") and s.get("type") != "UNK")
            if len(types_in_cluster) > 1:
                # skip grouping with conflicting types, allow unclustered fallback to handle individually.
                continue

            # guardrail: location coreference check.
            if "LOC" in types_in_cluster and len(valid_ids) > 1:
                loc_names = list(dict.fromkeys(s["mention"] for s in cluster_spans))
                if len(loc_names) > 1:
                    has_conflict = False
                    for i in range(len(loc_names)):
                        for j in range(i + 1, len(loc_names)):
                            if not self._heuristic_match(loc_names[i], loc_names[j], type1="LOC", type2="LOC"):
                                has_conflict = True
                                break
                        if has_conflict:
                            break
                    if has_conflict:
                        # conflicting distinct locations grouped together - skip and leave to fallback.
                        continue

            for vid in valid_ids:
                claimed_indices.add(vid)

            raw_mentions_list = list(dict.fromkeys(s["mention"] for s in cluster_spans))
            proposed_canonical = str(c_data.get("canonical_name", "")).strip()
            if proposed_canonical and any(proposed_canonical.lower() == m.lower() for m in raw_mentions_list):
                canonical = next(m for m in raw_mentions_list if proposed_canonical.lower() == m.lower())
            else:
                canonical = max(raw_mentions_list, key=len)

            etype = str(c_data.get("entity_type", cluster_spans[0].get("type", "UNK"))).strip().upper()
            if etype not in ("PER", "LOC", "GRP"):
                etype = "UNK"

            qids = [str(q).strip().upper() for q in c_data.get("predicted_qids", []) if re.match(r"^Q\d+$", str(q).strip(), re.IGNORECASE)]

            structured_clusters.append(
                EntityCluster(
                    cluster_id=len(structured_clusters),
                    canonical_name=canonical,
                    entity_type=etype,
                    raw_mentions=raw_mentions_list,
                    mention_indices=valid_ids,
                    spans=cluster_spans,
                    context_summary=str(c_data.get("context_summary", "")).strip(),
                    predicted_qids=qids,
                )
            )

        # assign unclustered mentions to individual fallback clusters.
        for idx, span in enumerate(spans):
            if idx not in claimed_indices:
                structured_clusters.append(
                    EntityCluster(
                        cluster_id=len(structured_clusters),
                        canonical_name=span["mention"],
                        entity_type=span.get("type", "UNK"),
                        raw_mentions=[span["mention"]],
                        mention_indices=[idx],
                        spans=[span],
                        context_summary=f"Unclustered mention: {span['mention']}",
                    )
                )

        # sequential re-indexing from 0 to N-1.
        for final_idx, cluster in enumerate(structured_clusters):
            cluster.cluster_id = final_idx

        return structured_clusters

    @staticmethod
    def _build_occurrence_snippet(
        document_text: str,
        span: Dict[str, Any],
        radius: int = 80,
    ) -> str:
        """Build a short local context snippet highlighting one exact mention occurrence as [[mention]]."""
        mention = str(span.get("mention", "")).strip()
        if not document_text:
            return f"[[{mention}]]"
        text_len = len(document_text)
        try:
            s_pos = max(0, min(text_len, int(span.get("start_char", 0))))
            e_pos = max(s_pos, min(text_len, int(span.get("end_char", s_pos))))
        except (TypeError, ValueError):
            return f"[[{mention}]]"

        left_start = max(0, s_pos - radius)
        right_end = min(text_len, e_pos + radius)
        if left_start > 0:
            sp_idx = document_text.find(" ", left_start)
            if sp_idx != -1 and sp_idx < s_pos:
                left_start = sp_idx + 1
        if right_end < text_len:
            sp_idx = document_text.rfind(" ", e_pos, right_end)
            if sp_idx != -1 and sp_idx > e_pos:
                right_end = sp_idx

        tag_re = re.compile(r"</?(?:START(?:\s+[^>]*)?|END)>", re.IGNORECASE)
        left_clean = tag_re.sub("", document_text[left_start:s_pos])
        right_clean = tag_re.sub("", document_text[e_pos:right_end])
        prefix = "..." if left_start > 0 else ""
        suffix = "..." if right_end < text_len else ""
        snippet = f"{prefix}{left_clean}[[{mention}]]{right_clean}{suffix}"
        return re.sub(r"\s+", " ", snippet).strip()

    def cluster_none(
        self,
        document_text: str,
        spans: List[Dict[str, Any]],
    ) -> List[EntityCluster]:
        """Disable coreference merging by placing every mention span in its own singleton cluster."""
        if not spans:
            return []

        singleton_clusters: List[EntityCluster] = []
        for idx, span in enumerate(spans):
            mention = span["mention"]
            canonical = span.get("canonical_name") or mention
            snippet = self._build_occurrence_snippet(document_text, span)
            singleton_clusters.append(
                EntityCluster(
                    cluster_id=idx,
                    canonical_name=canonical,
                    entity_type=span.get("type", "UNK"),
                    raw_mentions=[mention],
                    mention_indices=[idx],
                    spans=[span],
                    context_summary=f"Target occurrence #{idx + 1} (marked in [[...]]): \"{snippet}\"",
                )
            )
        return singleton_clusters


class GPTEntityLinker:
    """End-to-end entity linker implementing full Wikidata Model Context Protocol (MCP) capabilities."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "Google AI Studio (Gemini)",
        num_gpus: int = 1,
        gemini_model: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        extraction_model: Optional[str] = None,
        chunk_size: int = 3500,
        chunk_overlap: int = 350,
        mcp_endpoint: str = "https://wd-mcp.wmcloud.org/mcp/",
        mcp_mode: str = "agentic",
        max_agent_steps: int = 5,
        sparql_verification: bool = True,
        contextual_search: bool = True,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        enable_thinking: bool = False,
        prompt_config_path: Optional[Union[str, Path]] = None,
        max_candidates: int = 10,
        context_window_chars: int = 1200,
        doc_language: str = "en",
        clustering_mode: str = "hybrid",
        cache_path: Union[str, Path] = ".cache/wikidata_mcp_cache.sqlite",
        wikidata_user_agent: Optional[str] = None,
        contact_email: Optional[str] = None,
        trust_remote_code: Optional[bool] = None,
        system_instruction: Optional[str] = None,
        usage_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        ner_engine: str = "Auto (language-routed)",
        ner_language: str = "auto",
        ner_threshold: float = 0.45,
        ner_config: Optional[str] = None,
        ner_offline: bool = False,
        batch_grouping: bool = True,
        lazy_load_llm: bool = True,
        debugger: Optional[Any] = None,
        debug_ui: bool = False,
        debug_to_log: bool = False,
    ):
        """Initialize the model backend, Wikidata MCP client, and coreference clusterer."""
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.mcp_endpoint = mcp_endpoint
        self.mcp_mode = mcp_mode
        self.max_agent_steps = max_agent_steps
        self.sparql_verification = sparql_verification
        self.contextual_search = bool(contextual_search)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self._requested_enable_thinking = bool(enable_thinking)
        self.enable_thinking = bool(enable_thinking)
        self.prompt_config_path = prompt_config_path
        self._max_candidates = max(1, int(max_candidates))
        self.context_window_chars = context_window_chars
        self.doc_language = doc_language
        self.clustering_mode = clustering_mode
        self.contact_email = _resolve_contact_email(contact_email)
        self.trust_remote_code = _resolve_trust_remote_code(trust_remote_code)
        self.usage_callback = usage_callback
        self.chunk_size = max(500, int(chunk_size))
        self.chunk_overlap = max(50, int(chunk_overlap))

        # initialize live debugging and terminal logging manager.
        if debugger is not None:
            self.debugger = debugger
        elif (debug_ui or debug_to_log) and DEBUGGER_AVAILABLE:
            self.debugger = EntityLinkerDebugger(version_tag="wikidata_mcp", debug_ui=debug_ui, debug_to_log=debug_to_log)
        else:
            self.debugger = None

        # NER configuration attributes.
        self.ner_engine = ner_engine
        self.ner_language = ner_language
        self.ner_threshold = ner_threshold
        self.ner_config = ner_config
        self.ner_offline = ner_offline
        self.batch_grouping = batch_grouping
        self.lazy_load_llm = lazy_load_llm
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self._hf_loaded = False
        self.last_detected_language: Optional[str] = None
        self.last_detector_backend: str = ""
        self.last_ner_fallback_notice: Optional[str] = None
        self.last_recommended_spacy_models: List[str] = []

        # initialize Wikidata MCP client.
        self.mcp_client = WikidataMCPClient(
            mcp_endpoint=mcp_endpoint,
            cache_path=cache_path,
            contact_email=self.contact_email,
            user_agent=wikidata_user_agent,
            default_limit=self._max_candidates,
            debugger=self.debugger,
        )

        # initialize SPARQL graph verifier.
        self.sparql_verifier = SPARQLRelationshipVerifier(self.mcp_client)

        # resolve inference backend.
        self.backend = "gemini" if (self.device == "Google AI Studio (Gemini)" or gemini_model) else "huggingface"
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self.usage_tracker = None
        self.num_gpus = max(1, int(num_gpus))

        if self.backend == "gemini":
            if GEMINI_CLIENT_AVAILABLE:
                env_key, env_model, env_limit = gemini_client.get_gemini_config()
                if not self.gemini_api_key:
                    self.gemini_api_key = env_key
                if not self.gemini_model:
                    self.gemini_model = env_model or "gemini-2.5-flash"
                self.usage_tracker = gemini_client.UsageTracker(max_requests=env_limit)
            if not self.gemini_model:
                self.gemini_model = "gemini-2.5-flash"
            self.extraction_model = extraction_model or self.gemini_model or "gemini-2.5-flash"
            logger.info(f"Initialized Google AI Studio backend with model: {self.gemini_model} (extraction: {self.extraction_model})")
            self.model = None
            self.tokenizer = None
        else:
            self.extraction_model = extraction_model or self.model_name_or_path
            self.model = None
            self.tokenizer = None

        # Initialize prompt dispatcher early and validate --enable_thinking support immediately.
        active_model_name = self.gemini_model if self.backend == "gemini" else self.model_name_or_path
        self.prompt_dispatcher = PromptDispatcher.from_model(
            model_name_or_path=active_model_name,
            tokenizer=self.tokenizer,
            model_config=getattr(self.model, "config", None),
            backend=self.backend,
            config_path=self.prompt_config_path,
        )
        self.enable_thinking = self.prompt_dispatcher.resolve_enable_thinking(
            requested=self._requested_enable_thinking,
            model_name_override=active_model_name,
            emit_warning=True,
            debugger=self.debugger,
        )
        self._thinking_warning_emitted = self._requested_enable_thinking and not self.enable_thinking

        # establish locked GPU device immediately for all subtasks if CUDA is targeted.
        primary_idx = 0
        if self.device in ("cuda", "auto"):
            primary_idx = setup_gpu_device(num_gpus=self.num_gpus, debugger=getattr(self, "debugger", None))
        self.primary_gpu_idx = primary_idx
        self._last_logged_session_time = getattr(self.debugger, "_session_start_time", None) if getattr(self, "debugger", None) else None

        if self.backend == "huggingface" and not self.lazy_load_llm:
            self._ensure_hf_model_loaded()

        self.system_instruction = system_instruction or (
            DEFAULT_AGENT_SYSTEM_INSTRUCTION if self.mcp_mode in ("agentic", "hybrid") else DEFAULT_GUIDED_SYSTEM_INSTRUCTION
        )

        # initialize mention clusterer.
        self.clusterer = MentionClusterer(generate_fn=self._generate_llm_text)

        # initialize modular NER pipeline synchronized with the primary GPU device.
        if NER_AVAILABLE:
            self.ner_pipeline = get_ner_pipeline(
                llm_generate_fn=self._generate_llm_text,
                engine=self.ner_engine,
                language=self.ner_language,
                min_confidence=self.ner_threshold,
                offline_mode=self.ner_offline,
                cache_dir=Path(cache_path).parent if cache_path else ".cache",
                target_device=self.primary_gpu_idx if self.device in ("cuda", "auto") else None,
            )
            if self.ner_config:
                try:
                    self.ner_pipeline.registry.load_config_file(self.ner_config)
                except Exception as err:
                    logger.warning(f"Could not load custom NER config '{self.ner_config}': {err}")
        else:
            self.ner_pipeline = None

    @property
    def max_candidates(self) -> int:
        """Return the maximum number of entity candidates retrieved per query."""
        return self._max_candidates

    @max_candidates.setter
    def max_candidates(self, value: int) -> None:
        """Set the maximum candidate count and propagate it to the MCP client."""
        self._max_candidates = max(1, int(value))
        if hasattr(self, "mcp_client") and self.mcp_client is not None:
            self.mcp_client.default_limit = self._max_candidates

    def _log_gpu_status(self) -> None:
        """Emit detailed host GPU status and allocation decision lines to the active debugger session."""
        debugger = getattr(self, "debugger", None)
        if not debugger or not hasattr(debugger, "log_settings"):
            return

        cur_session_time = getattr(debugger, "_session_start_time", None)
        if cur_session_time is not None and getattr(self, "_last_logged_session_time", None) == cur_session_time:
            return

        if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_gpu_decision_report"):
            try:
                for line in gpu_manager.get_gpu_decision_report(max_gpus=self.num_gpus):
                    debugger.log_settings(line)
                self._last_logged_session_time = cur_session_time
            except Exception:
                pass
        elif self.device in ("cuda", "auto"):
            debugger.log_settings(
                f"Configured GPU device: primary cuda:{getattr(self, 'primary_gpu_idx', 0)}, limit: {self.num_gpus} GPU(s)."
            )
            self._last_logged_session_time = cur_session_time

    _log_gpu_decision = _log_gpu_status

    def _ensure_hf_model_loaded(self) -> None:
        """Ensure Hugging Face causal language model is loaded in memory prior to generation."""
        if self._hf_loaded and self.model is not None:
            return
        primary_idx = 0
        if self.device in ("cuda", "auto"):
            primary_idx = setup_gpu_device(num_gpus=self.num_gpus, debugger=getattr(self, "debugger", None))
        self.primary_gpu_idx = primary_idx
        self._init_huggingface_model(load_in_4bit=self.load_in_4bit, load_in_8bit=self.load_in_8bit)
        self._hf_loaded = True

    def unload_hf_model(self) -> None:
        """Unload the Hugging Face model and tokenizer and release all allocated GPU memory."""
        if getattr(self, "model", None) is not None:
            try:
                from accelerate.hooks import remove_hook_from_submodules
                remove_hook_from_submodules(self.model)
            except Exception:
                pass
            try:
                self.model.to("cpu")
            except Exception:
                pass
            self.model = None
        if getattr(self, "tokenizer", None) is not None:
            self.tokenizer = None
        self._hf_loaded = False
        if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "release_gpu_memory"):
            gpu_manager.release_gpu_memory()
        elif TRANSFORMERS_AVAILABLE:
            import gc
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        logger.info("Unloaded language model and released GPU memory.")

    def _clear_cuda_cache(self) -> None:
        """Release unused cached CUDA allocator blocks between documents without unloading the model."""
        if self.backend != "huggingface" or not TRANSFORMERS_AVAILABLE:
            return
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def _init_huggingface_model(self, load_in_4bit: bool = False, load_in_8bit: bool = False) -> None:
        """Load tokenizer and causal language model into memory using Hugging Face transformers."""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers and torch are required for local Hugging Face inference. "
                "Install them or select 'Google AI Studio (Gemini)' as device."
            )

        logger.info(f"Loading Hugging Face model and tokenizer: {self.model_name_or_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=self.trust_remote_code,
        )

        quant_cfg = None
        if load_in_4bit:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif load_in_8bit:
            quant_cfg = BitsAndBytesConfig(load_in_8bit=True)

        torch_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        target_device = "cuda" if (self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available())) else "cpu"
        primary_gpu_idx = getattr(self, "primary_gpu_idx", None)
        if primary_gpu_idx is None:
            if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_primary_gpu"):
                primary_gpu_idx = gpu_manager.get_primary_gpu()
            else:
                primary_gpu_idx = 0

        device_map = None
        max_memory = None
        if target_device == "cuda":
            total_gpus = torch.cuda.device_count()
            effective_gpus = min(max(1, self.num_gpus), total_gpus)
            if effective_gpus <= 1:
                # strictly isolate model to the single chosen GPU; prevents Accelerate from allocating on remaining GPUs.
                device_map = {"": primary_gpu_idx}
            else:
                if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_selected_gpus"):
                    selected_gpus = gpu_manager.get_selected_gpus()[:effective_gpus]
                else:
                    selected_gpus = list(range(effective_gpus))
                explicit_map = build_balanced_device_map(
                    model_name_or_path=self.model_name_or_path,
                    selected_gpus=selected_gpus,
                    trust_remote_code=self.trust_remote_code,
                )
                if explicit_map is not None:
                    device_map = explicit_map
                else:
                    device_map = "auto"
                    max_memory = {}
                    for g_idx in selected_gpus:
                        try:
                            free_b, _ = torch.cuda.mem_get_info(g_idx)
                            allocatable_gib = max(1, int((free_b / (1024 ** 3)) - 1))
                            max_memory[g_idx] = f"{allocatable_gib}GiB"
                        except Exception:
                            max_memory[g_idx] = "20GiB"

        load_kwargs: Dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "trust_remote_code": self.trust_remote_code,
        }
        if device_map is not None:
            load_kwargs["device_map"] = device_map
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
        if quant_cfg is not None:
            load_kwargs["quantization_config"] = quant_cfg

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            **load_kwargs,
        )
        self.model.eval()

        # Refresh prompt dispatcher with loaded tokenizer Jinja template and model config.
        self.prompt_dispatcher = PromptDispatcher.from_model(
            model_name_or_path=self.model_name_or_path,
            tokenizer=self.tokenizer,
            model_config=getattr(self.model, "config", None),
            backend="huggingface",
            config_path=self.prompt_config_path,
        )
        self.enable_thinking = self.prompt_dispatcher.resolve_enable_thinking(
            requested=self._requested_enable_thinking,
            model_name_override=self.model_name_or_path,
            emit_warning=not getattr(self, "_thinking_warning_emitted", False),
            debugger=self.debugger,
        )
        if getattr(self, "debugger", None) and hasattr(self.debugger, "log_settings"):
            prof = self.prompt_dispatcher.profile
            self.debugger.log_settings(
                f"Prompt dispatcher profile: family={prof.family}, tool_mode={prof.tool_mode}, "
                f"supports_thinking={prof.supports_thinking}, enable_thinking={self.enable_thinking}"
            )
        logger.info(
            f"Language model loaded (dispatcher family={self.prompt_dispatcher.profile.family}, "
            f"tool_mode={self.prompt_dispatcher.profile.tool_mode}, enable_thinking={self.enable_thinking})."
        )

    def _generate_hf_parsed(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
    ):
        """Render, tokenize without double-BOS, generate with model stop tokens, and parse output."""
        self._ensure_hf_model_loaded()
        token_limit = max_tokens if max_tokens is not None else self.max_new_tokens
        dispatcher = self.prompt_dispatcher
        prompt, used_chat_template = dispatcher.render_chat_prompt(
            messages=messages,
            tools=tools,
            enable_thinking=self.enable_thinking,
        )

        pri_idx = getattr(self, "primary_gpu_idx", 0)
        target_device = (
            self.model.device
            if hasattr(self.model, "device")
            else (torch.device(f"cuda:{pri_idx}") if (self.device in ("cuda", "auto") and torch.cuda.is_available()) else torch.device("cpu"))
        )
        inputs = None
        outputs = None
        gen_tokens = None
        try:
            inputs = dispatcher.tokenize_prompt(
                prompt,
                device=target_device,
                used_chat_template=used_chat_template,
            )
            prompt_len = int(inputs["input_ids"].shape[1])
            gen_kwargs = dispatcher.get_generation_kwargs(
                model=self.model,
                max_new_tokens=token_limit,
                temperature=self.temperature,
            )
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)
            gen_tokens = outputs[0][prompt_len:].detach().cpu()
            return dispatcher.decode_and_parse(gen_tokens)
        finally:
            del gen_tokens
            del outputs
            del inputs

    def _generate_llm_text(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        model_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Execute text generation against the configured backend with optional model and token overrides."""
        token_limit = max_tokens if max_tokens is not None else self.max_new_tokens
        if self.backend == "gemini":
            if not GEMINI_CLIENT_AVAILABLE:
                raise ImportError("gemini_client module is required for Google AI Studio backend.")
            target_model = model_override or self.gemini_model
            resp, _ = gemini_client.generate_gemini_content(
                api_key=self.gemini_api_key,
                model=target_model,
                user_prompt=user_prompt,
                system_instruction=system_prompt,
                temperature=self.temperature,
                max_output_tokens=token_limit,
                tracker=self.usage_tracker,
            )
            if self.usage_callback and self.usage_tracker:
                self.usage_callback(self.usage_tracker.get_summary())
            return resp.strip()
        else:
            messages: List[Dict[str, Any]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            parsed = self._generate_hf_parsed(messages=messages, tools=None, max_tokens=token_limit)
            return parsed.visible_text.strip()

    def _run_gemini_agent_loop(
        self,
        system_instruction: str,
        user_prompt: str,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Execute autonomous function-calling loop with Google AI Studio Gemini model and Wikidata MCP tools."""
        clean_model = self.gemini_model.strip()
        if clean_model.startswith("models/"):
            clean_model = clean_model[len("models/") :]

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={self.gemini_api_key}"

        # construct Gemini function declarations from canonical MCP tools.
        tools_payload = [{"function_declarations": PromptDispatcher.normalize_tools_for_gemini(WIKIDATA_MCP_TOOL_DECLARATIONS)}]

        conversation_contents: List[Dict[str, Any]] = [
            {"role": "user", "parts": [{"text": user_prompt}]}
        ]

        tool_calls_log: List[Dict[str, Any]] = []
        final_text = ""

        for step in range(self.max_agent_steps):
            request_body: Dict[str, Any] = {
                "contents": conversation_contents,
                "tools": tools_payload,
                "generationConfig": {
                    "temperature": float(self.temperature),
                    "maxOutputTokens": int(self.max_new_tokens),
                },
                "system_instruction": {"parts": [{"text": system_instruction}]},
            }

            req_bytes = json.dumps(request_body).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=req_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
            except Exception as err:
                logger.warning(f"Gemini agent request failed on step {step + 1}: {err}")
                break

            candidates = resp_json.get("candidates", [])
            if not candidates:
                break

            candidate_content = candidates[0].get("content", {})
            parts = candidate_content.get("parts", [])
            conversation_contents.append({"role": "model", "parts": parts})

            # check for function call.
            function_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            text_parts = [p["text"] for p in parts if "text" in p]
            if text_parts:
                final_text = "\n".join(text_parts).strip()

            if not function_calls:
                # model concluded without further tool calls.
                break

            # execute tool calls against Wikidata MCP client.
            for f_call in function_calls:
                t_name = f_call.get("name")
                t_args = f_call.get("args", {})
                if t_name == "search_items":
                    t_args["limit"] = self.max_candidates
                logger.info(f"MCP tool invoked: {t_name}({t_args})")

                try:
                    t_result = self.mcp_client.call_tool(t_name, t_args)
                except Exception as err:
                    t_result = {"error": str(err)}

                candidate_qids: List[str] = []
                candidate_items_map = {}
                if t_name == "search_items" and isinstance(t_result, list):
                    for it in t_result:
                        if isinstance(it, dict) and it.get("id"):
                            qid = it["id"]
                            candidate_qids.append(qid)
                            candidate_items_map[qid] = it
                elif t_name in ("get_item", "get_statements") and isinstance(t_result, dict):
                    qid = t_result.get("id") or (t_args.get("item_id") if isinstance(t_args, dict) else "")
                    if qid:
                        candidate_qids = [qid]
                        candidate_items_map[qid] = t_result

                tool_calls_log.append({
                    "step": step + 1,
                    "tool": t_name,
                    "args": t_args,
                    "candidate_qids": candidate_qids,
                    "candidate_items": candidate_items_map,
                    "result_summary": str(t_result)[:300],
                })

                # feed function response back into conversation history.
                conversation_contents.append({
                    "role": "function",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": t_name,
                                "response": {"name": t_name, "content": t_result},
                            }
                        }
                    ],
                })

        return final_text, tool_calls_log

    def _run_local_agent_loop(
        self,
        system_instruction: str,
        user_prompt: str,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Execute autonomous multi-turn tool-calling loop via PromptDispatcher (native tools or ReAct fallback)."""
        self._ensure_hf_model_loaded()
        dispatcher = self.prompt_dispatcher
        hf_tools = PromptDispatcher.normalize_tools_for_hf(WIKIDATA_MCP_TOOL_DECLARATIONS)

        agent_sys = (
            f"{system_instruction}\n\n"
            "Inspect all returned candidates carefully. Select the Q-identifier strictly from candidate items "
            "returned by search_items or get_item. Do not guess or invent Q-numbers from memory. "
            "If no candidate matches, conclude with <SELECTED_ID>NIL</SELECTED_ID>. "
            "When ready to conclude, briefly explain your reasoning and output: "
            "<SELECTED_ID>QXXXXXX</SELECTED_ID> or <SELECTED_ID>NIL</SELECTED_ID>."
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": agent_sys},
            {"role": "user", "content": user_prompt},
        ]

        tool_calls_log: List[Dict[str, Any]] = []
        final_text = ""
        format_retried = False

        for step in range(self.max_agent_steps):
            parsed = self._generate_hf_parsed(messages=messages, tools=hf_tools)
            final_text = parsed.visible_text or parsed.raw_text

            if not parsed.tool_calls:
                if "<SELECTED_ID>" in final_text:
                    break
                if (
                    not format_retried
                    and not tool_calls_log
                    and step < self.max_agent_steps - 1
                ):
                    format_retried = True
                    messages.append({"role": "assistant", "content": final_text})
                    if dispatcher.profile.tool_mode == "native":
                        retry_msg = (
                            "Please invoke search_items using a contextual query combining the entity name with "
                            "its domain or type (for example query='Lincoln automobile' or query='Lincoln city'), "
                            "or conclude with <SELECTED_ID>QXXXXXX</SELECTED_ID> or <SELECTED_ID>NIL</SELECTED_ID>."
                        )
                    else:
                        retry_msg = (
                            "Observation: Format error. Output strictly either:\n"
                            "Action: search_items\n"
                            'Action Input: {"query": "<entity name> <context keyword>", "language": "en"}\n'
                            "or conclude with <SELECTED_ID>QXXXXXX</SELECTED_ID> or <SELECTED_ID>NIL</SELECTED_ID>."
                        )
                    messages.append({"role": "user", "content": retry_msg})
                    continue
                break

            messages.append(dispatcher.format_assistant_tool_call_message(parsed))

            for tc in parsed.tool_calls:
                t_name = tc.name
                t_args = dict(tc.arguments or {})
                if t_name == "search_items":
                    if "query" not in t_args:
                        for alias_key in ("q", "name", "entity", "search_term", "term", "text"):
                            if alias_key in t_args and str(t_args[alias_key]).strip():
                                t_args["query"] = str(t_args[alias_key]).strip()
                                break
                    t_args["limit"] = self.max_candidates

                logger.info(f"Local agent MCP tool invoked ({dispatcher.profile.tool_mode}): {t_name}({t_args})")
                try:
                    t_result = self.mcp_client.call_tool(t_name, t_args)
                except Exception as err:
                    t_result = {"error": str(err)}

                candidate_qids: List[str] = []
                candidate_items_map: Dict[str, Any] = {}
                if t_name == "search_items" and isinstance(t_result, list):
                    for it in t_result:
                        if isinstance(it, dict) and it.get("id"):
                            qid = it["id"]
                            candidate_qids.append(qid)
                            candidate_items_map[qid] = it
                elif t_name in ("get_item", "get_statements") and isinstance(t_result, dict):
                    qid = t_result.get("id") or (t_args.get("item_id") if isinstance(t_args, dict) else "")
                    if qid:
                        candidate_qids = [qid]
                        candidate_items_map[qid] = t_result

                tool_calls_log.append({
                    "step": step + 1,
                    "tool": t_name,
                    "args": t_args,
                    "candidate_qids": candidate_qids,
                    "candidate_items": candidate_items_map,
                    "result_summary": str(t_result)[:300],
                })

                # Compact observation for conversation history.
                if t_name == "search_items" and isinstance(t_result, list):
                    cand_lines = []
                    for idx, it in enumerate(t_result, start=1):
                        qid = it.get("id", "")
                        label = it.get("label", "")
                        desc = it.get("description", "")
                        aliases = it.get("aliases", [])
                        al_str = f" (aliases: {', '.join(aliases[:3])})" if aliases else ""
                        cand_lines.append(f"Candidate {idx}: {qid} | {label} | {desc}{al_str}")
                    obs_str = f"Found {len(t_result)} candidate items:\n" + "\n".join(cand_lines)
                elif t_name == "get_item" and isinstance(t_result, dict):
                    qid = t_result.get("id") or (t_args.get("item_id") if isinstance(t_args, dict) else "")
                    label = t_result.get("label", "")
                    desc = t_result.get("description", "")
                    aliases = t_result.get("aliases", [])
                    al_str = f", aliases: {', '.join(aliases[:4])}" if aliases else ""
                    claims = t_result.get("claims", {})
                    obs_str = f"Item {qid}: {label} — {desc}{al_str}\nClaims: {json.dumps(claims, ensure_ascii=False)}"
                else:
                    obs_str = json.dumps(t_result, ensure_ascii=False)
                    if len(obs_str) > 1000:
                        obs_str = obs_str[:1000] + "... [truncated]"

                messages.append(
                    dispatcher.format_tool_result_message(
                        tool_name=t_name,
                        tool_call_id=tc.call_id,
                        result_text=obs_str,
                    )
                )

        return final_text, tool_calls_log

    # Keep backwards-compatible alias.
    _run_react_agent_loop = _run_local_agent_loop

    def detect_entities(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        extraction_model: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Extract all entity mentions matching requested types using the language model in a language-agnostic manner."""
        allowed = [t.upper() for t in entity_types] if entity_types else ["PER", "LOC", "GRP"]
        if getattr(self, "ner_pipeline", None) is not None:
            doc_res = self.ner_pipeline.extract_document(
                text=text,
                entity_types=allowed,
                forced_language=self.ner_language if self.ner_language != "auto" else None,
                engine_override=self.ner_engine,
            )
            return [
                {
                    "surface_mention": s.mention,
                    "canonical_name": s.canonical_name,
                    "type": s.type,
                    "context_quote": "",
                }
                for s in doc_res.spans
            ]
        type_descriptions = {
            "PER": "People and individuals (e.g. historical figures, rulers, authors, philosophers, contemporary persons)",
            "LOC": "Places and locations (e.g. cities, regions, countries, rivers, mountains, archaeological sites)",
            "GRP": "Groups and organizations (e.g. tribes, factions, dynasties, religious or political entities, institutions)",
        }
        types_info = "\n".join([f"- {t}: {type_descriptions.get(t, t)}" for t in allowed])

        sys_prompt = (
            "You are an expert multilingual named entity recognition system. "
            "Your task is to identify named entities occurring in the provided text in any language "
            "(including inflected forms in Slavic, Romance, Germanic, Classical, or non-Latin scripts) "
            "that belong strictly to the specified categories."
        )
        user_prompt = (
            f"Extract all named entities from the text below that match these categories:\n"
            f"{types_info}\n\n"
            f"Text:\n\"\"\"{text}\"\"\"\n\n"
            "Instructions:\n"
            "1. Extract EVERY person, location, and group appearing anywhere in the text thoroughly and exhaustively.\n"
            "2. 'surface_mention': Copy the exact substring as it appears character-for-character in the text (including inflected case endings, original capitalization, and archaic spelling).\n"
            "3. 'canonical_name': Provide the standard, nominative encyclopedic form of the name in the primary language or English.\n"
            "4. 'context_quote': Provide a 3-6 word excerpt from the text containing this mention to ensure unique anchoring.\n"
            "5. 'type': The category code ('PER', 'LOC', or 'GRP').\n"
            "6. Output strictly a JSON array of objects in this format:\n"
            "[\n"
            '  {"surface_mention": "exact text mention", "canonical_name": "Standard Name", "type": "PER", "context_quote": "preceding exact text mention following"}\n'
            "]\n"
            "7. If no entities match, return an empty JSON array: []. Output only the JSON array."
        )

        model_to_use = extraction_model or self.extraction_model or self.gemini_model
        raw_response = self._generate_llm_text(
            user_prompt=user_prompt,
            system_prompt=sys_prompt,
            model_override=model_to_use,
            max_tokens=4096,
        )
        return self._parse_detected_entities(raw_response, allowed)

    @staticmethod
    def _parse_detected_entities(raw_response: str, allowed_types: List[str]) -> List[Dict[str, Any]]:
        """Parse entity mentions and categories from raw model output."""
        cleaned = _strip_think_blocks(raw_response)
        # strip markdown code blocks if present.
        match_fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, re.DOTALL)
        if match_fence:
            cleaned = match_fence.group(1).strip()
        else:
            first_bracket = cleaned.find("[")
            last_bracket = cleaned.rfind("]")
            if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
                cleaned = cleaned[first_bracket : last_bracket + 1].strip()
            elif first_bracket != -1:
                cleaned = cleaned[first_bracket:].strip().rstrip(",") + "\n]"

        parsed: List[Dict[str, Any]] = []
        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        m = str(item.get("surface_mention") or item.get("mention", "")).strip()
                        c = str(item.get("canonical_name") or m).strip()
                        t = str(item.get("type", "")).strip().upper()
                        q = str(item.get("context_quote", "")).strip()
                        if m and t in allowed_types:
                            parsed.append({
                                "surface_mention": m,
                                "canonical_name": c,
                                "type": t,
                                "context_quote": q,
                            })
                return parsed
        except Exception:
            pass

        block_pattern = re.compile(r"\{[^{}]*\}", re.DOTALL)
        for block_match in block_pattern.finditer(raw_response):
            block = block_match.group(0)
            try:
                obj = json.loads(block)
                if isinstance(obj, dict):
                    m = str(obj.get("surface_mention") or obj.get("mention", "")).strip()
                    c = str(obj.get("canonical_name") or m).strip()
                    t = str(obj.get("type", "")).strip().upper()
                    q = str(obj.get("context_quote", "")).strip()
                    if m and t in allowed_types:
                        parsed.append({
                            "surface_mention": m,
                            "canonical_name": c,
                            "type": t,
                            "context_quote": q,
                        })
            except Exception:
                continue

        return parsed

    def detect_entity_spans(self, text: str, entity_types: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Detect entity mentions and locate their start and end character offsets across arbitrary length documents."""
        if not text or not text.strip():
            return []

        allowed = [t.upper() for t in entity_types] if entity_types else ["PER", "LOC", "GRP"]
        if getattr(self, "ner_pipeline", None) is not None:
            doc_res = self.ner_pipeline.extract_document(
                text=text,
                entity_types=allowed,
                forced_language=self.ner_language if self.ner_language != "auto" else None,
                engine_override=self.ner_engine,
            )
            return [s.to_dict() for s in doc_res.spans]

        chunks = chunk_text_with_overlap(text, chunk_size=self.chunk_size, overlap=self.chunk_overlap)
        all_spans: List[Dict[str, Any]] = []

        for chunk_start, chunk_end, chunk_text in chunks:
            detected = self.detect_entities(chunk_text, entity_types=entity_types)
            if not detected:
                continue

            for item in detected:
                surface = item.get("surface_mention") or item.get("mention", "")
                canonical = item.get("canonical_name") or surface
                etype = item.get("type", "UNK")
                quote = item.get("context_quote", "")

                if not surface:
                    continue

                # 1. find exact matches of surface in chunk text.
                match_indices: List[Tuple[int, int]] = []
                idx = chunk_text.find(surface)
                while idx != -1:
                    match_indices.append((idx, idx + len(surface)))
                    idx = chunk_text.find(surface, idx + 1)

                # 2. case-insensitive match fallback if exact casing fails.
                if not match_indices:
                    esc = re.escape(surface)
                    pre = r"\b" if surface[0].isalnum() else ""
                    suf = r"\b" if surface[-1].isalnum() else ""
                    for m in re.finditer(f"{pre}{esc}{suf}", chunk_text, re.IGNORECASE):
                        match_indices.append(m.span())
                    if not match_indices:
                        for m in re.finditer(esc, chunk_text, re.IGNORECASE):
                            match_indices.append(m.span())

                if not match_indices:
                    continue

                # 3. context quote anchoring if multiple occurrences exist in the chunk.
                chosen_span = match_indices[0]
                if len(match_indices) > 1 and quote:
                    q_idx = chunk_text.find(quote)
                    if q_idx == -1:
                        q_match = re.search(re.escape(quote), chunk_text, re.IGNORECASE)
                        if q_match:
                            q_idx = q_match.start()
                    if q_idx != -1:
                        q_end = q_idx + len(quote)
                        for s_cand, e_cand in match_indices:
                            if q_idx <= s_cand and e_cand <= q_end:
                                chosen_span = (s_cand, e_cand)
                                break

                local_s, local_e = chosen_span
                abs_s = chunk_start + local_s
                abs_e = chunk_start + local_e

                all_spans.append({
                    "mention": text[abs_s:abs_e],
                    "canonical_name": canonical,
                    "type": etype,
                    "start_char": abs_s,
                    "end_char": abs_e,
                })

        # deduplicate overlapping mentions across chunk boundaries.
        all_spans.sort(key=lambda x: (x["start_char"], -(x["end_char"] - x["start_char"])))
        unique_spans: List[Dict[str, Any]] = []
        claimed: List[Tuple[int, int]] = []

        for span in all_spans:
            s = span["start_char"]
            e = span["end_char"]
            if not any(s < ce and e > cs for cs, ce in claimed):
                claimed.append((s, e))
                unique_spans.append(span)

        unique_spans.sort(key=lambda x: x["start_char"])
        return unique_spans

    def _effective_wikidata_language(self) -> str:
        """Return a valid Wikimedia language code, never passing 'auto' or empty strings."""
        raw = (self.doc_language or "").strip().lower()
        if not raw or raw == "auto":
            return "en"
        if raw == "grc":
            return "el"
        return raw

    def _build_contextual_search_queries(
        self,
        cluster: EntityCluster,
        context_text: str = "",
    ) -> List[Tuple[str, bool]]:
        """Build ordered list of (query_str, is_contextual) tuples for Wikidata MCP retrieval."""
        ordered: List[Tuple[str, bool]] = []
        seen_lower: Set[str] = set()

        def _add_query(q_str: str, is_ctx: bool) -> None:
            cleaned = re.sub(r"\s+", " ", str(q_str or "")).strip().strip('"').strip("'")
            if not cleaned:
                return
            key = cleaned.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                ordered.append((cleaned, is_ctx))

        # 1. Contextual semantic queries when contextual_search is enabled.
        if getattr(self, "contextual_search", True):
            snippet = (cluster.context_summary or context_text[:600] or "").strip()
            if snippet:
                qe_sys = (
                    "You generate concise Wikidata semantic search queries for entity disambiguation. "
                    "Output strictly a JSON list of 2 short English or target-language search strings."
                )
                qe_user = (
                    f"Target mention: {cluster.canonical_name} (category: {cluster.entity_type})\n"
                    f"Local context: {snippet}\n\n"
                    "Return a JSON array of 2 concise Wikidata search queries combining the mention with "
                    "its contextual role, type, or domain (for example [\"Lincoln automobile\", \"Lincoln Motor Company\"] "
                    "or [\"Lincoln city\", \"Lincoln Nebraska\"]). Output only the JSON array."
                )
                try:
                    raw_qe = self._generate_llm_text(
                        user_prompt=qe_user,
                        system_prompt=qe_sys,
                        max_tokens=64,
                    )
                    cleaned_qe, _ = strip_thinking_and_extract(raw_qe)
                    arr_match = re.search(r"\[.*?\]", cleaned_qe, flags=re.DOTALL)
                    if arr_match:
                        parsed_list = json.loads(arr_match.group(0))
                        if isinstance(parsed_list, list):
                            for item in parsed_list[:2]:
                                if isinstance(item, str) and len(item.strip()) <= 80:
                                    _add_query(item, True)
                except Exception as err:
                    logger.debug(f"Contextual query expansion skipped due to parse/LLM error: {err}")

            # Deterministic type-hint fallback if LLM expansion produced nothing and type is known.
            if not any(is_ctx for _, is_ctx in ordered):
                type_hints = {
                    "PER": "person",
                    "LOC": "city place",
                    "GRP": "organization",
                }
                hint = type_hints.get((cluster.entity_type or "").upper())
                if hint:
                    _add_query(f"{cluster.canonical_name} {hint}", True)

        # 2. Raw surface queries so unambiguous exact matches remain directly reachable.
        _add_query(cluster.canonical_name, False)
        for m in cluster.raw_mentions:
            if len([q for q, is_ctx in ordered if not is_ctx]) >= 2:
                break
            _add_query(m, False)

        return ordered

    @staticmethod
    def _compute_type_compatibility_adjustment(entity_type: str, claims: Dict[str, Any]) -> float:
        """Compute a gentle P31 instance-of compatibility adjustment when cluster entity_type is known."""
        etype = (entity_type or "").upper()
        if etype not in ("PER", "LOC", "GRP") or not isinstance(claims, dict):
            return 0.0
        inst_labels = " ".join(str(x).lower() for x in claims.get("instance_of", []))
        inst_qids = set(claims.get("instance_of_qids", []))
        if not inst_labels and not inst_qids:
            return 0.0

        is_human = ("Q5" in inst_qids) or ("human" in inst_labels)
        is_loc = bool(inst_qids & {"Q515", "Q6256", "Q7270", "Q165", "Q4022", "Q8502", "Q2221906", "Q486972"}) or any(
            kw in inst_labels for kw in ("city", "country", "location", "settlement", "river", "mountain", "sea", "town", "village")
        )
        is_grp = bool(inst_qids & {"Q43229", "Q1053008", "Q4830453", "Q783794"}) or any(
            kw in inst_labels for kw in ("organization", "company", "dynasty", "tribe", "institution", "business")
        )

        if etype == "PER":
            return 0.08 if is_human else (-0.08 if (is_loc or is_grp) else 0.0)
        if etype == "LOC":
            return 0.08 if is_loc else (-0.08 if is_human else 0.0)
        if etype == "GRP":
            return 0.08 if is_grp else (-0.05 if is_human else 0.0)
        return 0.0

    def _retrieve_mcp_candidates_for_cluster(
        self,
        cluster: EntityCluster,
        context_text: str = "",
    ) -> List[CandidateEntity]:
        """Retrieve, batch-enrich, and prominence-rerank candidates using Wikidata MCP tools."""
        query_plan = self._build_contextual_search_queries(cluster=cluster, context_text=context_text)
        pool_target = max(20, self.max_candidates * 2)
        lang_to_search = self._effective_wikidata_language()

        # Track each candidate Q-ID with its best contextual and raw retrieval ranks.
        raw_by_qid: Dict[str, Dict[str, Any]] = {}
        best_ctx_rank: Dict[str, int] = {}
        best_raw_rank: Dict[str, int] = {}

        def _record_hits(items: Any, is_contextual: bool) -> None:
            if not isinstance(items, list):
                return
            for rank_idx, it in enumerate(items, start=1):
                if not isinstance(it, dict):
                    continue
                qid = it.get("id")
                if not qid:
                    continue
                if qid not in raw_by_qid:
                    if len(raw_by_qid) >= pool_target:
                        continue
                    raw_by_qid[qid] = it
                if is_contextual:
                    if qid not in best_ctx_rank or rank_idx < best_ctx_rank[qid]:
                        best_ctx_rank[qid] = rank_idx
                else:
                    if qid not in best_raw_rank or rank_idx < best_raw_rank[qid]:
                        best_raw_rank[qid] = rank_idx

        # 1. Query search_items across contextual and raw queries.
        for q_str, is_ctx in query_plan:
            if len(raw_by_qid) >= pool_target and not is_ctx:
                break
            items = self.mcp_client.call_tool(
                "search_items",
                {"query": q_str, "language": lang_to_search, "limit": self.max_candidates},
            )
            _record_hits(items, is_contextual=is_ctx)

            # Alternate check for Greek (Classical grc / Modern el).
            if self.doc_language in ("grc", "el") and len(raw_by_qid) < 3:
                alt_lang = "grc" if lang_to_search == "el" else "el"
                items_alt = self.mcp_client.call_tool(
                    "search_items",
                    {"query": q_str, "language": alt_lang, "limit": self.max_candidates},
                )
                _record_hits(items_alt, is_contextual=is_ctx)

            # English fallback if non-English yields few results.
            if lang_to_search != "en" and len(raw_by_qid) < 3:
                items_en = self.mcp_client.call_tool(
                    "search_items",
                    {"query": q_str, "language": "en", "limit": self.max_candidates},
                )
                _record_hits(items_en, is_contextual=is_ctx)

        if not raw_by_qid:
            return []

        # 2. Batch-enrich the entire candidate pool in one wbgetentities call.
        pool_qids = list(raw_by_qid.keys())[:pool_target]
        batch_details = self.mcp_client.get_items_batch(pool_qids, language=lang_to_search)

        norm_canonical = normalize_text(cluster.canonical_name)
        norm_variants = {normalize_text(m) for m in cluster.raw_mentions if normalize_text(m)}

        scored_entries: List[Tuple[float, CandidateEntity]] = []
        for qid in pool_qids:
            it = raw_by_qid[qid]
            item_details = batch_details.get(qid, {})
            if not isinstance(item_details, dict):
                item_details = {}

            label = item_details.get("label") or it.get("label", "")
            desc = item_details.get("description") or it.get("description", "")
            aliases = item_details.get("aliases") or it.get("aliases", [])
            claims = item_details.get("claims", {})
            sitelinks = item_details.get("sitelinks", {})
            sitelink_count = int(item_details.get("sitelink_count", it.get("sitelink_count", len(sitelinks))))

            # Lexical match component (0.35 - 0.65).
            norm_label = normalize_text(label)
            lexical_score = 0.35
            if norm_label == norm_canonical or norm_label in norm_variants:
                lexical_score = 0.65
            elif any(norm_label.startswith(v) or v.startswith(norm_label) for v in norm_variants if v):
                lexical_score = 0.58
            elif any(normalize_text(al) == norm_canonical for al in aliases):
                lexical_score = 0.55
            elif any(normalize_text(al) in norm_variants for al in aliases):
                lexical_score = 0.50

            # Contextual query rank bonus (strongest signal for homonym disambiguation, up to +0.35).
            ctx_bonus = 0.0
            if qid in best_ctx_rank:
                ctx_rank = best_ctx_rank[qid]
                ctx_bonus = 0.35 * (1.0 / (1.0 + 0.25 * (ctx_rank - 1)))
            elif qid in best_raw_rank:
                raw_rank = best_raw_rank[qid]
                ctx_bonus = 0.12 * (1.0 / (1.0 + 0.35 * (raw_rank - 1)))

            # Gently bounded sitelink prominence bonus (+0.00 to +0.15).
            prominence_bonus = 0.15 * min(1.0, math.log1p(max(0, sitelink_count)) / math.log1p(50))

            # Type compatibility adjustment (-0.08 to +0.08).
            type_adj = self._compute_type_compatibility_adjustment(cluster.entity_type, claims)

            pred_bonus = 0.20 if qid in cluster.predicted_qids else 0.0
            composite = max(0.0, min(1.0, lexical_score + ctx_bonus + prominence_bonus + type_adj + pred_bonus))

            scored_entries.append((
                composite,
                CandidateEntity(
                    entity_id=qid,
                    label=label,
                    desc=desc,
                    aliases=aliases,
                    claims=claims,
                    wikipedia_summary="",
                    match_score=composite,
                    sitelinks=sitelinks,
                ),
            ))

        # 3. Sort by composite score, keep top max_candidates, then fetch Wikipedia summaries only for winners.
        scored_entries.sort(key=lambda pair: pair[0], reverse=True)
        candidates = [cand for _, cand in scored_entries[: self.max_candidates]]

        effective_wiki_lang = self._effective_wikidata_language()
        for cand in candidates:
            wp_title = cand.sitelinks.get(f"{effective_wiki_lang}wiki") or cand.sitelinks.get("enwiki") or cand.label
            wp_lang = effective_wiki_lang if f"{effective_wiki_lang}wiki" in cand.sitelinks else "en"
            cand.wikipedia_summary = self.mcp_client.get_wikipedia_summary(wp_title, lang=wp_lang)

        if getattr(self, "debugger", None):
            self.debugger.log_mcp(
                "CANDIDATES_RANKED",
                "mcp_retrieval",
                {
                    "cluster": cluster.canonical_name,
                    "queries": [q for q, _ in query_plan],
                    "pool_size": len(pool_qids),
                    "count": len(candidates),
                },
                [{"qid": c.entity_id, "label": c.label, "score": round(c.match_score, 2), "desc": c.desc} for c in candidates],
            )
        return candidates

    def _format_candidate_block(self, idx: int, cand: CandidateEntity) -> str:
        """Construct formatted text representation for an individual candidate."""
        aliases_str = ", ".join(cand.aliases[:6]) if cand.aliases else "None"
        claims_parts = []
        if cand.claims:
            if "instance_of" in cand.claims:
                claims_parts.append(f"Instance of: {', '.join(cand.claims['instance_of'])}")
            if "birth_date" in cand.claims:
                claims_parts.append(f"Born: {cand.claims['birth_date']}")
            if "death_date" in cand.claims:
                claims_parts.append(f"Died: {cand.claims['death_date']}")
            if "country_of_citizenship" in cand.claims:
                claims_parts.append(f"Citizenship: {', '.join(cand.claims['country_of_citizenship'])}")

        claims_str = f"- Claims: {' | '.join(claims_parts)}\n" if claims_parts else ""
        wiki_str = f"- Wikipedia summary:\n  {cand.wikipedia_summary}\n" if cand.wikipedia_summary else ""
        sparql_str = f"- SPARQL verified relations in document: {'; '.join(cand.sparql_verified_relations)}\n" if cand.sparql_verified_relations else ""

        return (
            f"Candidate {idx}:\n"
            f"- Entity ID: {cand.entity_id}\n"
            f"- Label: {cand.label if cand.label else cand.entity_id}\n"
            f"- Description: {cand.desc if cand.desc else 'No description available'}\n"
            f"- Known aliases: {aliases_str}\n"
            f"{claims_str}"
            f"{sparql_str}"
            f"{wiki_str}"
            f"- Lexical match score: {cand.match_score:.2f}"
        )

    def _parse_entity_id(self, response_text: str, candidate_ids: List[str]) -> Tuple[str, str]:
        """Extract selected entity ID from model output with regex fallbacks and candidate validation."""
        cleaned_text = _strip_think_blocks(response_text)
        match = re.search(r"<SELECTED_ID>\s*(Q\d+|NIL)\s*</SELECTED_ID>", cleaned_text, re.IGNORECASE)
        if match:
            cand_id = match.group(1).upper()
            if cand_id == "NIL" or not candidate_ids or cand_id in candidate_ids:
                return cand_id, cleaned_text
            # model returned a Q-ID not in candidate list: check if candidate is in reasoning.
            for cid in candidate_ids:
                if cid in cleaned_text:
                    if getattr(self, "debugger", None):
                        self.debugger.log_error(f"Selected ID '{cand_id}' not in retrieved candidates; recovered valid candidate '{cid}' mentioned in reasoning.")
                    return cid, cleaned_text
            return cand_id, cleaned_text

        q_matches = re.findall(r"\bQ\d+\b", cleaned_text)
        if q_matches:
            valid_set = set(candidate_ids)
            for qid in q_matches:
                if qid in valid_set:
                    if getattr(self, "debugger", None):
                        self.debugger.log_error(f"Missing <SELECTED_ID> tag in LLM response; matched Q-ID '{qid}' from response text.")
                    return qid, cleaned_text

        if candidate_ids:
            if getattr(self, "debugger", None):
                self.debugger.log_error(f"Missing <SELECTED_ID> tag and no candidate mentioned in LLM response. Defaulted to candidate_ids[0] ('{candidate_ids[0]}').")
            return candidate_ids[0], cleaned_text
        return "NIL", cleaned_text

    def _extract_cluster_context_window(
        self,
        document_text: str,
        cluster: EntityCluster,
    ) -> str:
        """Extract a bounded context excerpt centered on a cluster's mentions for long documents."""
        max_chars = int(getattr(self, "context_window_chars", 0) or 0)
        if max_chars <= 0 or len(document_text) <= max_chars:
            return document_text

        text_len = len(document_text)
        valid_spans: List[Tuple[int, int]] = []
        for sp in getattr(cluster, "spans", []) or []:
            if isinstance(sp, dict) and "start_char" in sp and "end_char" in sp:
                try:
                    s_pos = max(0, min(text_len, int(sp["start_char"])))
                    e_pos = max(s_pos, min(text_len, int(sp["end_char"])))
                    valid_spans.append((s_pos, e_pos))
                except (TypeError, ValueError):
                    continue

        if not valid_spans:
            cut = document_text.rfind(" ", 0, max_chars)
            return document_text[: cut if cut > max_chars // 2 else max_chars].strip()

        valid_spans.sort(key=lambda pair: pair[0])
        if len(valid_spans) <= 3:
            chosen = valid_spans
        else:
            chosen = [valid_spans[0], valid_spans[len(valid_spans) // 2], valid_spans[-1]]

        per_span_budget = max(200, max_chars // len(chosen))
        half = per_span_budget // 2
        raw_windows: List[Tuple[int, int]] = []
        for s_pos, e_pos in chosen:
            w_start = max(0, s_pos - half)
            w_end = min(text_len, e_pos + half)
            if w_start > 0:
                sp_idx = document_text.find(" ", w_start)
                if sp_idx != -1 and sp_idx < s_pos:
                    w_start = sp_idx + 1
            if w_end < text_len:
                sp_idx = document_text.rfind(" ", e_pos, w_end)
                if sp_idx != -1 and sp_idx > e_pos:
                    w_end = sp_idx
            raw_windows.append((w_start, w_end))

        merged_windows: List[Tuple[int, int]] = []
        for w_start, w_end in sorted(raw_windows):
            if merged_windows and w_start <= merged_windows[-1][1] + 20:
                prev_s, prev_e = merged_windows[-1]
                merged_windows[-1] = (prev_s, max(prev_e, w_end))
            else:
                merged_windows.append((w_start, w_end))

        excerpts = [document_text[w_s:w_e].strip() for w_s, w_e in merged_windows if document_text[w_s:w_e].strip()]
        return "\n[...]\n".join(excerpts) if excerpts else document_text[:max_chars].strip()

    def link_cluster(
        self,
        document_text: str,
        cluster: EntityCluster,
        all_clusters: Optional[List[EntityCluster]] = None,
    ) -> Dict[str, Any]:
        """Perform candidate retrieval and disambiguation for an entity cluster using Wikidata MCP tools."""
        tool_calls_log: List[Dict[str, Any]] = []
        context_text = self._extract_cluster_context_window(document_text, cluster)

        if self.mcp_mode == "agentic":
            # 1. autonomous agentic mode: LLM directly uses Wikidata MCP tools.
            effective_lang = self._effective_wikidata_language()
            user_prompt = (
                f"Document text:\n\"\"\"{context_text}\"\"\"\n\n"
                f"Document language code: {effective_lang}\n"
                f"Target entity cluster to disambiguate:\n"
                f"- Canonical name: {cluster.canonical_name}\n"
                f"- Entity category: {cluster.entity_type}\n"
                f"- Mentions in document: {', '.join(cluster.raw_mentions)}\n"
                f"- Context summary: {cluster.context_summary}\n\n"
                "Instructions:\n"
                f"1. Infer the target mention's role or domain from the local context (especially any [[...]]-marked occurrence) and call search_items (language='{effective_lang}', limit={self.max_candidates}) with a context-enriched semantic query (for example '{cluster.canonical_name} <domain/type keyword>').\n"
                f"2. If search_items returns irrelevant homonyms, refine your contextual keywords and retry search_items. Use get_item (language='{effective_lang}'), get_statements, or execute_sparql to cross-reference document facts.\n"
                "3. You must select the Q-identifier strictly from the candidate items returned by the tools. Do not invent Q-numbers from memory. If no candidate matches, output <SELECTED_ID>NIL</SELECTED_ID>.\n"
                "4. Once you determine the correct entity, explain your reasoning and conclude with:\n"
                "<SELECTED_ID>QXXXXXX</SELECTED_ID> or <SELECTED_ID>NIL</SELECTED_ID>."
            )

            if self.backend == "gemini":
                raw_response, tool_calls_log = self._run_gemini_agent_loop(
                    system_instruction=self.system_instruction,
                    user_prompt=user_prompt,
                )
            else:
                raw_response, tool_calls_log = self._run_react_agent_loop(
                    system_instruction=self.system_instruction,
                    user_prompt=user_prompt,
                )

            # extract referenced candidate IDs and metadata from tool calls.
            found_qids: List[str] = []
            candidate_metadata: Dict[str, Dict[str, Any]] = {}
            for t_log in tool_calls_log:
                qid = t_log.get("args", {}).get("item_id")
                if qid and qid not in found_qids:
                    found_qids.append(qid)
                for cqid in t_log.get("candidate_qids", []):
                    if cqid and cqid not in found_qids:
                        found_qids.append(cqid)
                for cqid, c_meta in t_log.get("candidate_items", {}).items():
                    if cqid not in candidate_metadata:
                        candidate_metadata[cqid] = c_meta

            if not cluster.candidates and found_qids:
                cluster.candidates = [
                    CandidateEntity(
                        entity_id=qid,
                        desc=candidate_metadata.get(qid, {}).get("description") or candidate_metadata.get(qid, {}).get("desc") or "",
                        aliases=candidate_metadata.get(qid, {}).get("aliases") or [],
                        label=candidate_metadata.get(qid, {}).get("label") or qid,
                    )
                    for qid in found_qids[: self.max_candidates]
                ]

            selected_id, reasoning = self._parse_entity_id(raw_response, found_qids)
            if not found_qids and selected_id == "NIL":
                # Deterministic MCP candidate fallback if agentic loop produced zero tool candidates.
                fallback_candidates = self._retrieve_mcp_candidates_for_cluster(cluster, context_text=context_text)
                if fallback_candidates:
                    cluster.candidates = fallback_candidates
                    cand_blocks = [
                        self._format_candidate_block(i, c)
                        for i, c in enumerate(fallback_candidates, start=1)
                    ]
                    ctx_summary_line = f"- Context summary: {cluster.context_summary}\n" if cluster.context_summary else ""
                    fallback_prompt = (
                        f"Context:\n\"\"\"{context_text}\"\"\"\n\n"
                        f"Target entity cluster:\n"
                        f"- Canonical name: {cluster.canonical_name}\n"
                        f"- Entity category: {cluster.entity_type}\n"
                        f"- Document mentions: {', '.join(cluster.raw_mentions)}\n"
                        f"{ctx_summary_line}\n"
                        "Candidate list (retrieved via Wikidata MCP fallback):\n"
                        f"{chr(10).join(cand_blocks)}\n\n"
                        "Output the single best entity ID in this format: "
                        "<SELECTED_ID>QXXXXXX</SELECTED_ID>. If none match, output <SELECTED_ID>NIL</SELECTED_ID>."
                    )
                    sel_resp = self._generate_llm_text(
                        fallback_prompt, DEFAULT_GUIDED_SYSTEM_INSTRUCTION
                    )
                    cand_ids = [c.entity_id for c in fallback_candidates]
                    selected_id, reasoning = self._parse_entity_id(sel_resp, cand_ids)
            cluster.selected_entity_id = selected_id
            cluster.reasoning = reasoning
            cluster.tool_calls_log = tool_calls_log

            if getattr(self, "debugger", None):
                self.debugger.log_llm(
                    self.gemini_model if self.backend == "gemini" else self.model_name_or_path,
                    f"Agentic cluster '{cluster.canonical_name}' resolved to {selected_id}",
                    details={"selected_id": selected_id, "reasoning": reasoning},
                )

            return {
                "canonical_name": cluster.canonical_name,
                "selected_entity_id": selected_id,
                "reasoning": reasoning,
                "tool_calls_log": tool_calls_log,
            }

        else:
            # 2. guided or hybrid MCP mode: structured retrieval + SPARQL graph verification.
            candidates = self._retrieve_mcp_candidates_for_cluster(cluster, context_text=context_text)
            cluster.candidates = candidates

            if not candidates:
                cluster.selected_entity_id = "NIL"
                cluster.reasoning = "No candidate entities discovered via Wikidata MCP tools."
                if getattr(self, "debugger", None):
                    self.debugger.log_llm(
                        self.extraction_model or self.gemini_model or self.model_name_or_path,
                        f"Cluster '{cluster.canonical_name}' resolved to NIL (no candidates)",
                        details={"selected_id": "NIL", "reasoning": cluster.reasoning},
                    )
                return {
                    "canonical_name": cluster.canonical_name,
                    "selected_entity_id": "NIL",
                    "reasoning": cluster.reasoning,
                    "candidates": [],
                }

            # SPARQL relationship verification with co-occurring entities in document.
            if self.sparql_verification and all_clusters:
                co_qids = []
                for other in all_clusters:
                    if other.cluster_id != cluster.cluster_id and other.selected_entity_id != "NIL":
                        co_qids.append(other.selected_entity_id)

                if co_qids:
                    cand_qids = [c.entity_id for c in candidates[:8]]
                    verif_map = self.sparql_verifier.verify_candidates_against_context_qids(cand_qids, co_qids)
                    for cand in candidates:
                        if cand.entity_id in verif_map:
                            cand.sparql_verified_relations = verif_map[cand.entity_id]

            candidate_blocks = [self._format_candidate_block(i, c) for i, c in enumerate(candidates, start=1)]
            candidates_str = "\n\n".join(candidate_blocks)

            ctx_summary_line = f"- Context summary: {cluster.context_summary}\n" if cluster.context_summary else ""
            prompt = (
                f"Context:\n\"\"\"{context_text}\"\"\"\n\n"
                f"Target entity cluster:\n"
                f"- Canonical name: {cluster.canonical_name}\n"
                f"- Entity category: {cluster.entity_type}\n"
                f"- Document mentions: {', '.join(cluster.raw_mentions)}\n"
                f"{ctx_summary_line}\n"
                f"Candidate list (retrieved and verified via Wikidata MCP):\n"
                f"{candidates_str}\n\n"
                "Instructions:\n"
                "1. Cross-reference the facts in the context with each candidate's details, claims, and SPARQL verified relations.\n"
                "2. Discard candidates whose active era, location, domain, or biographical facts contradict the context.\n"
                "3. Provide your concise reasoning.\n"
                "4. Output the single best entity ID in this format: <SELECTED_ID>QXXXXXX</SELECTED_ID>. If none match, output <SELECTED_ID>NIL</SELECTED_ID>."
            )

            if self.mcp_mode == "hybrid":
                # allow additional tool calls if ambiguous.
                if self.backend == "gemini":
                    raw_response, tool_calls_log = self._run_gemini_agent_loop(self.system_instruction, prompt)
                else:
                    raw_response, tool_calls_log = self._run_react_agent_loop(self.system_instruction, prompt)
            else:
                raw_response = self._generate_llm_text(prompt, self.system_instruction)

            cand_ids = [c.entity_id for c in candidates]
            selected_id, reasoning = self._parse_entity_id(raw_response, cand_ids)
            cluster.selected_entity_id = selected_id
            cluster.reasoning = reasoning
            cluster.tool_calls_log = tool_calls_log

            if getattr(self, "debugger", None):
                self.debugger.log_llm(
                    self.extraction_model or self.gemini_model or self.model_name_or_path,
                    f"Cluster '{cluster.canonical_name}' resolved to {selected_id}",
                    details={"selected_id": selected_id, "reasoning": reasoning},
                )

            return {
                "canonical_name": cluster.canonical_name,
                "selected_entity_id": selected_id,
                "reasoning": reasoning,
                "candidates": [
                    {
                        "entity_id": c.entity_id,
                        "label": c.label,
                        "desc": c.desc,
                        "match_score": c.match_score,
                        "sparql_verified_relations": c.sparql_verified_relations,
                    }
                    for c in candidates
                ],
                "tool_calls_log": tool_calls_log,
            }

    def link_entities(
        self,
        query: str,
        output_format: str = "json",
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        self_detect: bool = False,
        entity_types: Optional[List[str]] = None,
        precomputed_spans: Optional[List[Dict[str, Any]]] = None,
        detected_language: Optional[str] = None,
        _keep_model_loaded: bool = False,
    ) -> Union[List[str], str, List[Dict[str, Any]], Dict[str, Any]]:
        """Process a text document, cluster entity mentions, and disambiguate each cluster against live Wikidata MCP."""
        doc_lang = detected_language
        orig_doc_lang = self.doc_language
        self.last_detected_language = detected_language
        self.last_detector_backend = ""
        self.last_ner_fallback_notice = None
        self.last_recommended_spacy_models = []
        try:
            if getattr(self, "debugger", None):
                self.debugger.log_settings(f"Starting entity linking pipeline on input document ({len(query)} characters)...")
                if self.device in ("cuda", "auto"):
                    self._log_gpu_status()

            effective_forced_lang = (
                self.ner_language
                if self.ner_language != "auto"
                else (self.doc_language if self.doc_language not in ("auto", "en", "") else None)
            )

            # 1. extract mention spans.
            if precomputed_spans is not None:
                spans = precomputed_spans
                if getattr(self, "debugger", None):
                    self.debugger.log_ner(f"Loaded {len(spans)} precomputed spans.")
            elif self_detect:
                if getattr(self, "ner_pipeline", None) is not None:
                    if getattr(self, "debugger", None):
                        self.debugger.log_ner(f"Executing NER extraction (engine: '{self.ner_engine}', language: '{self.ner_language}', threshold: {self.ner_threshold})...")
                    if progress_callback:
                        progress_callback(0, 0, "Extracting entity mentions via NER...")
                    doc_res = self.ner_pipeline.extract_document(
                        text=query,
                        entity_types=entity_types,
                        forced_language=effective_forced_lang,
                        engine_override=self.ner_engine,
                    )
                    spans = [s.to_dict() for s in doc_res.spans]
                    if not doc_lang:
                        doc_lang = doc_res.detected_language
                    self.last_detected_language = doc_lang
                    self.last_detector_backend = getattr(doc_res, "detector_backend", "")
                    self.last_ner_fallback_notice = getattr(doc_res, "fallback_notice", None)
                    self.last_recommended_spacy_models = list(getattr(doc_res, "recommended_spacy_models", []) or [])

                    if self.last_ner_fallback_notice:
                        logger.warning(self.last_ner_fallback_notice)

                    if getattr(self, "debugger", None):
                        if doc_lang:
                            det_tag = f", detector: '{self.last_detector_backend}'" if self.last_detector_backend else ""
                            self.debugger.log_lang_detect(
                                f"Detected document language: '{doc_lang}' (confidence: {doc_res.language_confidence:.2f}{det_tag}, engine: '{doc_res.model_used}')."
                            )
                        if self.last_ner_fallback_notice:
                            self.debugger.log_ner(
                                f"NOTICE: {self.last_ner_fallback_notice}",
                                details={
                                    "detected_language": doc_lang,
                                    "model_used": doc_res.model_used,
                                    "recommended_spacy_models": self.last_recommended_spacy_models,
                                },
                            )
                        per_cnt = sum(1 for s in spans if s.get("type") == "PER")
                        loc_cnt = sum(1 for s in spans if s.get("type") == "LOC")
                        grp_cnt = sum(1 for s in spans if s.get("type") == "GRP")
                        other_cnt = len(spans) - per_cnt - loc_cnt - grp_cnt
                        self.debugger.log_ner(
                            f"NER extraction complete: found {len(spans)} entities ({per_cnt} PER, {loc_cnt} LOC, {grp_cnt} GRP, {other_cnt} other).",
                            details=[{"mention": s.get("mention"), "type": s.get("type"), "start": s.get("start_char"), "end": s.get("end_char")} for s in spans],
                        )
                else:
                    if getattr(self, "debugger", None):
                        self.debugger.log_ner("NER pipeline unavailable. Falling back to LLM self-detection.")
                    if progress_callback:
                        progress_callback(0, 0, "Extracting entity mentions via LLM...")
                    spans = self.detect_entity_spans(query, entity_types=entity_types)
                    if getattr(self, "debugger", None):
                        self.debugger.log_ner(f"LLM extraction found {len(spans)} entities.", details=spans)
            else:
                pattern = re.compile(r"<START>(.*?)<END>", re.DOTALL)
                spans = []
                for match in pattern.finditer(query):
                    spans.append({
                        "mention": match.group(1).strip(),
                        "start_char": match.span()[0],
                        "end_char": match.span()[1],
                        "type": "UNK",
                    })
                if getattr(self, "debugger", None):
                    self.debugger.log_ner(f"Extracted {len(spans)} tagged spans from query.", details=spans)

            # detect language when not yet determined (for example self_detect=False or LLM-only self-detection).
            if not doc_lang and (self.doc_language in ("auto", "") or effective_forced_lang is None) and LanguageDetector is not None:
                try:
                    det = LanguageDetector(forced_language=effective_forced_lang)
                    det_lang, det_conf = det.detect(query)
                    doc_lang = det_lang
                    self.last_detected_language = det_lang
                    self.last_detector_backend = getattr(det, "last_backend_used", "")
                    if getattr(self, "debugger", None):
                        self.debugger.log_lang_detect(
                            f"Detected document language: '{det_lang}' (confidence: {det_conf:.2f}, detector: '{self.last_detector_backend}')."
                        )
                except Exception as det_err:
                    logger.warning(f"Automatic language detection failed ({det_err}); defaulting document language.")
                    if getattr(self, "debugger", None):
                        self.debugger.log_lang_detect(f"Language detection unavailable ({det_err}); using '{self._effective_wikidata_language()}'.")

            # handle dynamic per-document language propagation.
            if doc_lang and (self.doc_language in ("auto", "en", "") or getattr(self, "ner_language", "auto") != "auto"):
                self.doc_language = doc_lang
                if getattr(self, "debugger", None):
                    self.debugger.log_lang_detect(f"Updated active pipeline document language to '{self.doc_language}'.")

            if not spans:
                if getattr(self, "debugger", None):
                    self.debugger.log_error("No entity mentions identified in input document.")
                logger.warning("No entity mentions identified in input query.")
                if output_format == "list":
                    return []
                elif output_format == "embedded":
                    return query
                elif output_format == "json":
                    return {
                        "original_text": query,
                        "embedded_text": query,
                        "entity_ids": [],
                        "total_entities": 0,
                        "entities": [],
                        "clusters": [],
                        "detected_language": self.last_detected_language or self._effective_wikidata_language(),
                        "detector_backend": self.last_detector_backend,
                        "ner_fallback_notice": self.last_ner_fallback_notice,
                        "recommended_spacy_models": self.last_recommended_spacy_models,
                    }
                elif output_format == "reasoned_txt":
                    return self.format_reasoned_text("", query, [], [])
                else:
                    return []

            if progress_callback:
                progress_callback(0, 0, "Clustering entity mentions...")
            # 2. cluster mentions across document.
            if getattr(self, "debugger", None):
                self.debugger.log_clustering(f"Clustering {len(spans)} mentions into coreferent clusters using mode '{self.clustering_mode}'...")
            if self.clustering_mode == "none":
                clusters = self.clusterer.cluster_none(query, spans)
            elif self.clustering_mode == "llm_coref":
                clusters = self.clusterer.cluster_llm_coref(query, spans)
            else:
                clusters = self.clusterer.cluster_hybrid(query, spans)

            if getattr(self, "debugger", None):
                self.debugger.log_clustering(
                    f"Clustering complete: formed {len(clusters)} clusters from {len(spans)} mentions.",
                    details=[{"cluster_id": c.cluster_id, "canonical_name": c.canonical_name, "entity_type": c.entity_type, "mentions": c.raw_mentions} for c in clusters],
                )

            logger.info(f"Grouped {len(spans)} mentions into {len(clusters)} coreferent clusters.")

            total_clusters = len(clusters)
            if progress_callback:
                progress_callback(0, total_clusters, "")

            cluster_iter = clusters
            if show_progress and TQDM_AVAILABLE:
                cluster_iter = tqdm(clusters, desc="Disambiguating clusters via MCP", unit="cluster", dynamic_ncols=True)

            # 3. link each cluster.
            for idx, cluster in enumerate(cluster_iter):
                if getattr(self, "debugger", None):
                    self.debugger.log_clustering(f"Disambiguating cluster [{idx + 1}/{total_clusters}]: '{cluster.canonical_name}' ({cluster.entity_type}) with mentions: {cluster.raw_mentions}")
                self.link_cluster(query, cluster, all_clusters=clusters)
                if progress_callback:
                    progress_callback(idx + 1, total_clusters, cluster.canonical_name)

            # 4. map cluster decisions back to individual spans.
            entities_result: List[Dict[str, Any]] = [{} for _ in range(len(spans))]
            for cluster in clusters:
                for s_idx in cluster.mention_indices:
                    span_data = spans[s_idx]
                    entities_result[s_idx] = {
                        "mention": span_data["mention"],
                        "start_char": span_data["start_char"],
                        "end_char": span_data["end_char"],
                        "type": span_data.get("type", cluster.entity_type),
                        "cluster_id": cluster.cluster_id,
                        "canonical_name": cluster.canonical_name,
                        "entity_id": cluster.selected_entity_id,
                        "reasoning": cluster.reasoning,
                        "tool_calls_count": len(cluster.tool_calls_log),
                        "candidate_details": [
                            {
                                "entity_id": c.entity_id,
                                "label": c.label,
                                "desc": c.desc,
                                "match_score": c.match_score,
                                "sparql_relations": c.sparql_verified_relations,
                            }
                            for c in cluster.candidates
                        ],
                    }

            entity_id_list = [e.get("entity_id", "NIL") for e in entities_result]

            if getattr(self, "debugger", None):
                self.debugger.log_result(
                    f"Entity linking completed: {len(clusters)} clusters and {len(spans)} spans linked.",
                    details={"cluster_resolutions": {c.canonical_name: c.selected_entity_id for c in clusters}},
                )

            # 5. format output.
            if output_format == "list":
                return entity_id_list

            elif output_format == "embedded":
                embedded_text = query
                for item in sorted(entities_result, key=lambda x: x["start_char"], reverse=True):
                    s_pos = item["start_char"]
                    e_pos = item["end_char"]
                    m_str = item["mention"]
                    replacement = f"<START KB_ID={item['entity_id']}>{m_str}<END>"
                    embedded_text = embedded_text[:s_pos] + replacement + embedded_text[e_pos:]
                return embedded_text

            elif output_format == "detailed":
                return entities_result

            elif output_format == "json":
                embedded_text = query
                for item in sorted(entities_result, key=lambda x: x["start_char"], reverse=True):
                    s_pos = item["start_char"]
                    e_pos = item["end_char"]
                    m_str = item["mention"]
                    replacement = f"<START KB_ID={item['entity_id']}>{m_str}<END>"
                    embedded_text = embedded_text[:s_pos] + replacement + embedded_text[e_pos:]

                clusters_json = [
                    {
                        "cluster_id": c.cluster_id,
                        "canonical_name": c.canonical_name,
                        "entity_type": c.entity_type,
                        "raw_mentions": c.raw_mentions,
                        "selected_entity_id": c.selected_entity_id,
                        "reasoning": c.reasoning,
                        "candidates_count": len(c.candidates),
                        "tool_calls_log": c.tool_calls_log,
                    }
                    for c in clusters
                ]
                return {
                    "original_text": query,
                    "embedded_text": embedded_text,
                    "entity_ids": entity_id_list,
                    "total_entities": len(entity_id_list),
                    "detected_language": self.last_detected_language or self._effective_wikidata_language(),
                    "detector_backend": self.last_detector_backend,
                    "ner_fallback_notice": self.last_ner_fallback_notice,
                    "recommended_spacy_models": self.last_recommended_spacy_models,
                    "clusters": clusters_json,
                    "entities": entities_result,
                }

            elif output_format == "reasoned_txt":
                embedded_text = query
                for item in sorted(entities_result, key=lambda x: x["start_char"], reverse=True):
                    s_pos = item["start_char"]
                    e_pos = item["end_char"]
                    m_str = item["mention"]
                    replacement = f"<START KB_ID={item['entity_id']}>{m_str}<END>"
                    embedded_text = embedded_text[:s_pos] + replacement + embedded_text[e_pos:]
                return self.format_reasoned_text("", embedded_text, clusters, entities_result)

            else:
                raise ValueError(f"Unknown output_format '{output_format}'. Use 'json', 'reasoned_txt', 'embedded', 'list', or 'detailed'.")
        finally:
            self.doc_language = orig_doc_lang
            if not _keep_model_loaded:
                self.unload_hf_model()
            else:
                self._clear_cuda_cache()

    def link_file(
        self,
        input_file_path: Union[str, Path],
        output_file_path: Optional[Union[str, Path]] = None,
        output_format: str = "json",
        show_progress: bool = True,
        self_detect: bool = False,
        entity_types: Optional[List[str]] = None,
        precomputed_spans: Optional[List[Dict[str, Any]]] = None,
        detected_language: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Union[List[str], str, List[Dict[str, Any]], Dict[str, Any]]:
        """Perform entity linking on an entire text file."""
        in_path = Path(input_file_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input file not found at: {in_path}")

        logger.info(f"Reading document file: {in_path}")
        with open(in_path, "r", encoding="utf-8", errors="ignore") as f:
            text_content = f.read()

        result = self.link_entities(
            query=text_content,
            output_format=output_format,
            show_progress=show_progress,
            self_detect=self_detect,
            entity_types=entity_types,
            precomputed_spans=precomputed_spans,
            detected_language=detected_language,
            progress_callback=progress_callback,
        )

        if output_file_path:
            out_p = Path(output_file_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as out_f:
                if isinstance(result, (dict, list)):
                    json.dump(result, out_f, indent=2, ensure_ascii=False)
                else:
                    out_f.write(str(result))
            logger.info(f"Results successfully saved to {out_p}")

        return result

    def link_directory(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path],
        output_format: str = "json",
        allowed_types: Optional[List[str]] = None,
        self_detect: bool = False,
        entity_types: Optional[List[str]] = None,
        overwrite: bool = False,
        preprocess_only: bool = False,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Bulk process all files in a directory."""
        in_path = Path(input_dir)
        out_path = Path(output_dir)
        if not in_path.is_dir():
            raise NotADirectoryError(f"Input directory does not exist: {in_path}")
        out_path.mkdir(parents=True, exist_ok=True)

        candidate_files = sorted([f for f in in_path.iterdir() if f.is_file() and f.suffix.lower() in (".tsv", ".txt")])
        total_files = len(candidate_files)
        logger.info(f"Found {total_files} file(s) for bulk processing in {in_path}.")

        results_summary: Dict[str, Any] = {"total_files": total_files, "processed": 0, "skipped": 0, "failed": 0, "files": []}
        out_ext = ".json" if output_format in ("json", "detailed") else ".txt"

        # Phase 1: batch NER pre-pass if self-detection and batch grouping are enabled.
        batch_spans_map: Dict[str, DocumentNERResult] = {}
        if self_detect and getattr(self, "batch_grouping", True) and getattr(self, "ner_pipeline", None) is not None:
            txt_files = [f for f in candidate_files if f.suffix.lower() == ".txt"]
            if txt_files:
                batch_inputs: List[BatchDocumentInput] = []
                for f_item in txt_files:
                    target_out = out_path / f"{f_item.stem}{out_ext}"
                    if not overwrite and target_out.exists() and target_out.stat().st_size > 0:
                        continue
                    try:
                        with open(f_item, "r", encoding="utf-8", errors="ignore") as in_f:
                            f_text = in_f.read()
                        batch_inputs.append(
                            BatchDocumentInput(
                                document_id=f_item.name,
                                text=f_text,
                                forced_language=(
                                    self.ner_language
                                    if self.ner_language != "auto"
                                    else (self.doc_language if self.doc_language not in ("auto", "en", "") else None)
                                ),
                                file_path=f_item,
                            )
                        )
                    except Exception as err:
                        logger.warning(f"Could not read {f_item.name} for batch NER: {err}")

                if batch_inputs:
                    logger.info(f"Running language-grouped batch NER pre-pass on {len(batch_inputs)} document(s)...")
                    batch_results = self.ner_pipeline.extract_batch(
                        documents=batch_inputs,
                        entity_types=entity_types,
                        engine_override=self.ner_engine,
                        progress_callback=progress_callback,
                    )
                    for b_res in batch_results:
                        batch_spans_map[b_res.document_id] = b_res
                        if getattr(b_res, "fallback_notice", None):
                            logger.warning(b_res.fallback_notice)
                            self.last_ner_fallback_notice = b_res.fallback_notice
                            self.last_detected_language = b_res.detected_language
                            self.last_recommended_spacy_models = list(getattr(b_res, "recommended_spacy_models", []) or [])
                            if getattr(self, "debugger", None):
                                self.debugger.log_ner(
                                    f"NOTICE ({b_res.document_id}): {b_res.fallback_notice}",
                                    details={"recommended_spacy_models": self.last_recommended_spacy_models},
                                )
                    if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "release_gpu_memory"):
                        gpu_manager.release_gpu_memory()
                    logger.info("Batch NER pre-pass completed. Proceeding to Wikidata entity linking.")

        # Phase 2: process files and link entities.
        total_valid_files = len(candidate_files)
        try:
            for file_idx, file_item in enumerate(candidate_files, 1):
                target_out = out_path / f"{file_item.stem}{out_ext}"
                if not overwrite and target_out.exists() and target_out.stat().st_size > 0:
                    results_summary["skipped"] += 1
                    continue

                try:
                    def make_cluster_callback():
                        def _cb(cur_c: int, tot_c: int, c_name: str):
                            if progress_callback and tot_c > 0:
                                progress_callback(
                                    f"Performing NEL on extracted spans: ({cur_c} of {tot_c}) (file {file_idx} of {total_valid_files}: {file_item.name})"
                                )
                            elif progress_callback and c_name:
                                progress_callback(
                                    f"{c_name} (file {file_idx} of {total_valid_files}: {file_item.name})"
                                )
                        return _cb

                    if file_item.suffix.lower() == ".tsv":
                        from utilities import bio_preprocessor
                        text_content = bio_preprocessor.preprocess_bio_tsv_file(input_file_path=file_item, allowed_types=allowed_types)
                        if preprocess_only:
                            with open(target_out, "w", encoding="utf-8") as out_f:
                                out_f.write(text_content)
                            results_summary["processed"] += 1
                            continue
                        res = self.link_entities(
                            query=text_content,
                            output_format=output_format,
                            self_detect=False,
                            progress_callback=make_cluster_callback() if progress_callback else None,
                            _keep_model_loaded=True,
                        )
                    else:
                        with open(file_item, "r", encoding="utf-8", errors="ignore") as in_f:
                            text_content = in_f.read()

                        pre_spans = None
                        det_lang = None
                        if file_item.name in batch_spans_map:
                            doc_res = batch_spans_map[file_item.name]
                            pre_spans = [s.to_dict() for s in doc_res.spans]
                            det_lang = doc_res.detected_language

                        res = self.link_entities(
                            query=text_content,
                            output_format=output_format,
                            self_detect=self_detect,
                            entity_types=entity_types,
                            precomputed_spans=pre_spans,
                            detected_language=det_lang,
                            progress_callback=make_cluster_callback() if progress_callback else None,
                            _keep_model_loaded=True,
                        )

                    with open(target_out, "w", encoding="utf-8") as out_f:
                        if isinstance(res, (dict, list)):
                            json.dump(res, out_f, indent=2, ensure_ascii=False)
                        else:
                            out_f.write(str(res))
                    results_summary["processed"] += 1
                except Exception as err:
                    logger.error(f"Error processing {file_item.name}: {err}")
                    results_summary["failed"] += 1
        finally:
            self.unload_hf_model()

        return results_summary

    @staticmethod
    def format_reasoned_text(
        source_name: str,
        embedded_text: str,
        clusters: List[EntityCluster],
        entities: List[Dict[str, Any]],
    ) -> str:
        """Format resolved text, cluster consensus, and model reasoning into a structured text report."""
        lines = []
        lines.append(f"=== DOCUMENT: {source_name or 'RESOLVED ENTITIES (WIKIDATA MCP)'} ===")
        lines.append(embedded_text)
        lines.append("")
        lines.append("=== ENTITY CLUSTER BREAKDOWN & MCP REASONING ===")
        lines.append(f"Total entity clusters: {len(clusters)} | Total mentions: {len(entities)}")
        lines.append("-" * 60)

        for cl in clusters:
            lines.append(f"Cluster #{cl.cluster_id}: \"{cl.canonical_name}\" [{cl.entity_type}] -> {cl.selected_entity_id}")
            lines.append(f"Mentions in document: {', '.join(cl.raw_mentions)}")
            if cl.tool_calls_log:
                lines.append(f"MCP tool calls executed ({len(cl.tool_calls_log)}):")
                for tc in cl.tool_calls_log:
                    lines.append(f"  - Step {tc['step']}: {tc['tool']} args={tc['args']}")
            lines.append(f"Model reasoning:\n{cl.reasoning}")
            if cl.candidates:
                lines.append("Candidates considered:")
                for cand in cl.candidates:
                    sel = " (SELECTED)" if cand.entity_id == cl.selected_entity_id else ""
                    lines.append(f"  * {cand.entity_id}{sel} (score: {cand.match_score:.2f}) [{cand.label}]: {cand.desc}")
                    if cand.sparql_verified_relations:
                        lines.append(f"    SPARQL relations: {', '.join(cand.sparql_verified_relations)}")
            lines.append("-" * 60)

        return "\n".join(lines)



def parse_cli_arguments() -> argparse.Namespace:
    """Parse command line arguments supporting Wikidata MCP options."""
    parser = argparse.ArgumentParser(
        description="Run live Wikidata Model Context Protocol (MCP) entity linking inference on documents or bulk directories."
    )
    # input source arguments.
    input_group = parser.add_mutually_exclusive_group(required=False)
    input_group.add_argument("--text", "-t", type=str, help="Input text string (contains <START>mention<END> tags, or plain text if --self_detect).")
    input_group.add_argument("--input_file", "-i", type=str, help="Path to input text file.")
    input_group.add_argument("--input_dir", "-id", type=str, help="Path to directory containing .tsv or .txt files for bulk processing.")

    # output arguments.
    parser.add_argument("--output_file", "-o", type=str, default=None, help="Optional path to save single file output result.")
    parser.add_argument("--output_dir", "-od", type=str, default=None, help="Directory where bulk processing output files will be saved.")
    parser.add_argument("--output_format", "-f", type=str, choices=["json", "reasoned_txt", "embedded", "list", "detailed"], default="json", help="Output format.")
    parser.add_argument("--bio_types", nargs="+", choices=["PER", "LOC", "GRP"], default=["PER", "LOC", "GRP"], help="Subset of entity types to extract from TSV files.")
    parser.add_argument("--preprocess_only", action="store_true", help="Preprocess TSV files without running model inference.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")

    # MCP arguments.
    parser.add_argument("--mcp_endpoint", type=str, default="https://wd-mcp.wmcloud.org/mcp/", help="URL of the Wikidata Model Context Protocol (MCP) server endpoint.")
    parser.add_argument("--mcp_mode", type=str, choices=["agentic", "guided", "hybrid"], default="agentic", help="MCP operation mode (agentic [default], guided, or hybrid).")
    parser.add_argument("--max_agent_steps", type=int, default=5, help="Maximum number of autonomous MCP tool calling steps per cluster.")
    parser.add_argument("--sparql_verification", action="store_true", default=True, help="Enable automated SPARQL graph verification between co-occurring entities.")
    parser.add_argument("--no_sparql_verification", dest="sparql_verification", action="store_false", help="Disable automated SPARQL graph verification.")
    parser.add_argument("--contextual_search", action="store_true", default=True, help="Enable context-aware LLM query expansion before Wikidata MCP search in guided/hybrid mode.")
    parser.add_argument("--no_contextual_search", dest="contextual_search", action="store_false", help="Disable context-aware LLM query expansion and search raw mention strings only.")

    # model and backend arguments.
    parser.add_argument("--model_name_or_path", "-m", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="Hugging Face model repository name or path.")
    parser.add_argument("--device", type=str, default="Google AI Studio (Gemini)", help="Backend / device: 'Google AI Studio (Gemini)', 'cuda', 'cpu', 'auto'.")
    parser.add_argument("--num_gpus", type=int, default=1, help="Maximum number of GPUs to allocate.")
    parser.add_argument("--gemini_model", type=str, default=None, help="Google AI Studio Gemini model name.")
    parser.add_argument("--gemini_api_key", type=str, default=None, help="Google AI Studio API key.")
    parser.add_argument("--load_in_4bit", action="store_true", help="Enable 4-bit NF4 quantization for local model.")
    parser.add_argument("--load_in_8bit", action="store_true", help="Enable 8-bit quantization for local model.")
    parser.add_argument("--temperature", type=float, default=0.1, help="Generation temperature.")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Maximum tokens generated per reasoning prompt.")
    parser.add_argument(
        "--enable_thinking",
        nargs="?",
        const=True,
        default=False,
        type=str_to_bool,
        help="Enable chain-of-thought thinking on models that support it (default: false; warns and defaults to false if unsupported).",
    )
    parser.add_argument(
        "--prompt_config",
        type=str,
        default=None,
        help="Optional path to a custom model prompt configuration JSON file (defaults to model_prompt_configs.json).",
    )
    parser.add_argument("--context_window_chars", type=int, default=1200, help="Contextual character window surrounding mentions.")
    parser.add_argument("--trust_remote_code", action="store_true", default=None, help="Allow custom models executing remote code (defaults to TRUST_REMOTE_CODE in .env).")
    parser.add_argument("--no_trust_remote_code", dest="trust_remote_code", action="store_false", help="Disable trust_remote_code even if enabled in .env.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress bar.")

    # live candidate generation arguments.
    parser.add_argument("--max_candidates", type=int, default=10, help="Maximum candidate entities retrieved live from Wikidata MCP.")
    parser.add_argument("--doc_language", type=str, default="en", help="Target document language code (e.g. 'la', 'en', 'de', 'fr').")
    parser.add_argument("--clustering_mode", type=str, choices=["hybrid", "llm_coref", "none"], default="hybrid", help="Mention clustering strategy (hybrid [default], llm_coref, or none for per-mention linking).")
    parser.add_argument("--cache_path", type=str, default=".cache/wikidata_mcp_cache.sqlite", help="Path to SQLite cache database.")
    parser.add_argument("--clear_cache", action="store_true", help="Purge all cached searches, entity claims, and MCP tool responses.")
    parser.add_argument("--wikidata_user_agent", type=str, default=None, help="Custom User-Agent header for Wikimedia API.")
    parser.add_argument("--contact_email", type=str, default=None, help="Valid contact email to interpolate into the User-Agent header for Wikimedia compliance.")

    # mention detection and prompt arguments.
    parser.add_argument("--self_detect", action="store_true", help="Enable model self-detection of entity mentions instead of relying on tags.")
    parser.add_argument("--entity_types", nargs="+", choices=["PER", "LOC", "GRP"], default=["PER", "LOC", "GRP"], help="Categories to self-detect.")
    parser.add_argument("--extraction_model", type=str, default="gemini-2.5-flash", help="Language model used for multilingual entity extraction (Stage 1).")
    parser.add_argument("--chunk_size", type=int, default=3500, help="Sliding-window chunk size in characters for long documents.")
    parser.add_argument("--chunk_overlap", type=int, default=350, help="Sliding-window overlap in characters between adjacent chunks.")
    parser.add_argument("--system_instruction", type=str, default=None, help="Custom system instruction prompt.")

    # NER plugin configuration arguments.
    parser.add_argument("--ner_engine", type=str, default="Auto (language-routed)", help="NER backend engine: 'Auto (language-routed)', 'GLiNER', 'XLM-RoBERTa / WikiNeural', 'Historical BERT (HIPE)', 'LatinCy', 'Greek NER', 'Qwen2.5 (Local fallback)', 'Gemini (Cloud fallback)'.")
    parser.add_argument("--ner_language", type=str, default="auto", help="Document language for NER: 'auto' or ISO code like 'la', 'grc', 'de', 'fr', 'en'.")
    parser.add_argument("--ner_threshold", type=float, default=0.45, help="Confidence threshold for probabilistic NER backends.")
    parser.add_argument("--ner_config", type=str, default=None, help="Path to custom JSON NER configuration / local models mapping file.")
    parser.add_argument("--no_ner_batch_grouping", dest="batch_grouping", action="store_false", default=True, help="Disable language-grouped batch scheduling in directory linking.")
    parser.add_argument("--ner_offline", action="store_true", default=False, help="Enforce strictly offline local files only loading for NER.")

    return parser.parse_args()


def cli_main() -> None:
    """CLI execution entrypoint."""
    args = parse_cli_arguments()

    if args.clear_cache and not (args.text or args.input_file or args.input_dir):
        client = WikidataMCPClient(mcp_endpoint=args.mcp_endpoint, cache_path=args.cache_path, contact_email=args.contact_email)
        cleared = client.clear_cache()
        print(f"Wikidata MCP cache successfully cleared ({cleared} records removed from {args.cache_path}).")
        return

    if not (args.text or args.input_file or args.input_dir):
        print("Error: one of --text, --input_file, or --input_dir must be provided.")
        sys.exit(1)

    if args.device in ("auto", "cuda"):
        setup_gpu_device(num_gpus=args.num_gpus)
        if TRANSFORMERS_AVAILABLE and torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    else:
        device = args.device

    logger.info(f"Initializing GPTEntityLinker with Wikidata MCP on backend/device: {device}")
    linker = GPTEntityLinker(
        model_name_or_path=args.model_name_or_path,
        device=device,
        num_gpus=args.num_gpus,
        gemini_model=args.gemini_model,
        gemini_api_key=args.gemini_api_key,
        extraction_model=args.extraction_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        mcp_endpoint=args.mcp_endpoint,
        mcp_mode=args.mcp_mode,
        max_agent_steps=args.max_agent_steps,
        sparql_verification=args.sparql_verification,
        contextual_search=args.contextual_search,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=args.enable_thinking,
        prompt_config_path=args.prompt_config,
        max_candidates=args.max_candidates,
        context_window_chars=args.context_window_chars,
        doc_language=args.doc_language,
        clustering_mode=args.clustering_mode,
        cache_path=args.cache_path,
        wikidata_user_agent=args.wikidata_user_agent,
        contact_email=args.contact_email,
        trust_remote_code=args.trust_remote_code,
        system_instruction=args.system_instruction,
        ner_engine=args.ner_engine,
        ner_language=args.ner_language,
        ner_threshold=args.ner_threshold,
        ner_config=args.ner_config,
        ner_offline=args.ner_offline,
        batch_grouping=args.batch_grouping,
    )

    if args.clear_cache:
        linker.mcp_client.clear_cache()

    show_progress = not args.quiet

    if args.input_dir:
        target_out_dir = args.output_dir or "output_wikidata_mcp"
        summary = linker.link_directory(
            input_dir=args.input_dir,
            output_dir=target_out_dir,
            output_format=args.output_format,
            allowed_types=args.bio_types,
            self_detect=args.self_detect,
            entity_types=args.entity_types,
            overwrite=args.overwrite,
            preprocess_only=args.preprocess_only,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    elif args.input_file:
        result = linker.link_file(
            input_file_path=args.input_file,
            output_file_path=args.output_file,
            output_format=args.output_format,
            show_progress=show_progress,
            self_detect=args.self_detect,
            entity_types=args.entity_types,
        )
        if not args.output_file:
            if isinstance(result, (dict, list)):
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print(result)

    else:
        result = linker.link_entities(
            query=args.text,
            output_format=args.output_format,
            show_progress=show_progress,
            self_detect=args.self_detect,
            entity_types=args.entity_types,
        )
        if args.output_file:
            out_p = Path(args.output_file)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as out_f:
                if isinstance(result, (dict, list)):
                    json.dump(result, out_f, indent=2, ensure_ascii=False)
                else:
                    out_f.write(str(result))
            logger.info(f"Results saved to {out_p}")
        else:
            if isinstance(result, (dict, list)):
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print(result)


class WikidataMCPEntityLinkerUI:
    """Interactive Jupyter Notebook user interface for live Wikidata MCP entity linking."""

    def __init__(
        self,
        gpu_limit: int = 1,
        debug_ui: bool = False,
        debug_to_log: bool = False,
    ):
        """Initialize UI controls and build interactive widget layout."""
        if not IPYWIDGETS_AVAILABLE:
            raise ImportError(
                "ipywidgets and IPython are required to run the interactive UI. "
                "Install them via: pip install ipywidgets"
            )
        self.gpu_limit = max(1, int(gpu_limit))
        self.debug_ui = debug_ui
        self.debug_to_log = debug_to_log
        self.debugger = EntityLinkerDebugger(
            version_tag="wikidata_mcp",
            debug_ui=debug_ui,
            debug_to_log=debug_to_log,
        ) if DEBUGGER_AVAILABLE else None
        self.linker: Optional[GPTEntityLinker] = None
        self._last_config: Dict[str, Any] = {}
        self._build_widgets()

    def _build_widgets(self):
        """Construct all UI components and wire event callbacks."""
        label_style = {"description_width": "160px"}

        # 1. model and backend widgets.
        self.dd_device = widgets.Dropdown(
            options=["Google AI Studio (Gemini)", "cuda", "cpu", "auto"],
            value="Google AI Studio (Gemini)",
            description="Device / backend:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.txt_extraction_model = widgets.Text(
            value="gemini-2.5-flash",
            description="Extraction model:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.txt_gemini_model = widgets.Text(
            value="gemini-2.5-flash",
            description="Reasoning model:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.txt_hf_model = widgets.Text(
            value="Qwen/Qwen2.5-7B-Instruct",
            description="Hugging Face model:",
            style=label_style,
            layout=widgets.Layout(width="420px", display="none"),
        )
        self.chk_4bit = widgets.Checkbox(
            value=False,
            description="4-bit quantization (NF4)",
            indent=False,
            layout=widgets.Layout(width="180px", display="none"),
        )
        self.chk_8bit = widgets.Checkbox(
            value=False,
            description="8-bit quantization",
            indent=False,
            layout=widgets.Layout(width="180px", display="none"),
        )
        initial_trust_remote = _resolve_trust_remote_code(None)
        self.chk_trust_remote_code = widgets.Checkbox(
            value=initial_trust_remote,
            description="Trust remote code (.env)",
            indent=False,
            tooltip="Allow custom Hugging Face models executing remote code (autoloaded from TRUST_REMOTE_CODE in .env).",
            layout=widgets.Layout(width="200px", display="none"),
        )
        self.chk_enable_thinking = widgets.Checkbox(
            value=False,
            description="Enable thinking",
            indent=False,
            disabled=True,
            tooltip="Enabling thinking causes a slowdown in throughput",
            layout=widgets.Layout(width="180px", display="none"),
        )
        # query available gpus on the system via gpu_manager.
        avail_gpus = gpu_manager.get_available_gpu_count() if GPU_MANAGER_AVAILABLE else 0
        gpu_options = list(range(1, max(1, avail_gpus) + 1))
        initial_gpu_limit = min(self.gpu_limit, max(1, avail_gpus))
        self.dd_num_gpus = widgets.Dropdown(
            options=gpu_options,
            value=initial_gpu_limit,
            description="GPU limit:",
            style=label_style,
            layout=widgets.Layout(width="420px", display="none"),
        )
        self.dd_gpu_limit = self.dd_num_gpus

        def _sync_thinking_widget(*_args):
            is_gemini = self.dd_device.value == "Google AI Studio (Gemini)"
            if is_gemini:
                self.chk_enable_thinking.value = False
                self.chk_enable_thinking.disabled = True
                self.chk_enable_thinking.layout.display = "none"
                return
            hf_name = self.txt_hf_model.value.strip()
            loaded_tok = (
                self.linker.tokenizer
                if (self.linker is not None and getattr(self.linker, "model_name_or_path", "") == hf_name)
                else None
            )
            supports = PromptDispatcher.model_supports_thinking(
                model_name_or_path=hf_name,
                tokenizer=loaded_tok,
                backend="huggingface",
            )
            self.chk_enable_thinking.layout.display = "block"
            self.chk_enable_thinking.disabled = not supports
            if not supports:
                self.chk_enable_thinking.value = False

        def on_device_change(change):
            is_gemini = change["new"] == "Google AI Studio (Gemini)"
            is_cuda = change["new"] in ("cuda", "auto")
            self.txt_extraction_model.layout.display = "block" if is_gemini else "none"
            self.txt_gemini_model.layout.display = "block" if is_gemini else "none"
            self.txt_hf_model.layout.display = "none" if is_gemini else "block"
            self.chk_4bit.layout.display = "none" if is_gemini else "block"
            self.chk_8bit.layout.display = "none" if is_gemini else "block"
            self.chk_trust_remote_code.layout.display = "none" if is_gemini else "block"
            _sync_thinking_widget()
            if is_cuda and GPU_MANAGER_AVAILABLE:
                cur_avail = max(1, gpu_manager.get_available_gpu_count())
                opts = list(range(1, cur_avail + 1))
                self.dd_num_gpus.options = opts
                if self.dd_num_gpus.value not in opts:
                    self.dd_num_gpus.value = 1
                self.dd_num_gpus.layout.display = "block"
                restrict_fn = getattr(gpu_manager, "restrict_gpus", None) or getattr(gpu_manager, "enforce_gpu_limit", None)
                if restrict_fn:
                    restrict_fn(max_gpus=int(self.dd_num_gpus.value), verbosity=0)
            elif is_cuda:
                self.dd_num_gpus.layout.display = "block"
            else:
                self.dd_num_gpus.layout.display = "none"

        def on_num_gpus_change(change):
            new_val = int(change["new"])
            self.gpu_limit = new_val
            if self.dd_device.value in ("cuda", "auto") and GPU_MANAGER_AVAILABLE:
                restrict_fn = getattr(gpu_manager, "restrict_gpus", None) or getattr(gpu_manager, "enforce_gpu_limit", None)
                if restrict_fn:
                    restrict_fn(max_gpus=new_val, verbosity=0)

        self.dd_device.observe(on_device_change, names="value")
        self.txt_hf_model.observe(_sync_thinking_widget, names="value")
        self.dd_num_gpus.observe(on_num_gpus_change, names="value")
        self._sync_thinking_widget = _sync_thinking_widget
        if self.dd_device.value in ("cuda", "auto"):
            self.dd_num_gpus.layout.display = "block"
        _sync_thinking_widget()

        # 2. Wikidata MCP configuration widgets.
        self.txt_mcp_endpoint = widgets.Text(
            value="https://wd-mcp.wmcloud.org/mcp/",
            description="Wikidata MCP URL:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.dd_mcp_mode = widgets.Dropdown(
            options=[
                ("Agentic: autonomous LLM tool calling (default)", "agentic"),
                ("Guided: candidate retrieval + SPARQL verification", "guided"),
                ("Hybrid: candidate pre-filtering + tool calling", "hybrid"),
            ],
            value="agentic",
            description="MCP mode:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.slider_agent_steps = widgets.IntSlider(
            value=5,
            min=1,
            max=10,
            step=1,
            description="Max tool steps:",
            style=label_style,
            layout=widgets.Layout(width="380px"),
        )
        self.chk_sparql_verif = widgets.Checkbox(
            value=True,
            description="SPARQL graph relationship verification",
            indent=False,
            layout=widgets.Layout(width="300px"),
        )
        self.chk_contextual_search = widgets.Checkbox(
            value=True,
            description="Context-aware MCP search queries",
            indent=False,
            tooltip="Generate short contextual Wikidata search queries before candidate retrieval in guided/hybrid mode.",
            layout=widgets.Layout(width="300px"),
        )

        self.txt_doc_language = widgets.Text(
            value="auto",
            description="Doc language (fallback):",
            tooltip="Set to 'auto' to enable dynamic per-document language detection for NER and Wikidata searches. Set a specific code (e.g. 'de') to force a manual override.",
            style=label_style,
            layout=widgets.Layout(width="320px"),
        )
        self.dd_clustering_mode = widgets.Dropdown(
            options=[
                ("Hybrid: heuristics + LLM merge (default)", "hybrid"),
                ("Single-pass LLM coreference prompt", "llm_coref"),
                ("None: per-mention linking (preserves homonyms)", "none"),
            ],
            value="hybrid",
            description="Clustering mode:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.slider_max_candidates = widgets.IntSlider(
            value=10,
            min=1,
            max=25,
            step=1,
            description="Max candidates:",
            style=label_style,
            layout=widgets.Layout(width="380px"),
        )
        self.slider_temperature = widgets.FloatSlider(
            value=0.1,
            min=0.0,
            max=1.0,
            step=0.05,
            description="Temperature:",
            style=label_style,
            layout=widgets.Layout(width="380px"),
        )

        # 3. cache management widgets.
        self.btn_clear_cache = widgets.Button(
            description="Clear MCP cache",
            button_style="warning",
            icon="trash",
            layout=widgets.Layout(width="210px"),
        )
        self.lbl_cache_status = widgets.HTML(
            value="",
            layout=widgets.Layout(margin="4px 0 0 10px"),
        )

        initial_email = _resolve_contact_email(None) or ""
        self.txt_contact_email = widgets.Text(
            value=initial_email,
            placeholder="e.g. researcher@university.edu",
            description="Contact email:",
            tooltip="Autoloaded from CONTACT_EMAIL in .env if set.",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        if not initial_email:
            initial_email_status = "<span style='color: #757575; font-size: 11px;'>Required for Wikimedia User-Agent compliance</span>"
        elif is_valid_email(initial_email):
            initial_email_status = "<span style='color: #2e7d32; font-size: 11px; font-weight: bold;'>Valid email address (loaded from .env)</span>"
        else:
            initial_email_status = "<span style='color: #d32f2f; font-size: 11px;'>Invalid email syntax (e.g. user@domain.com)</span>"
        self.lbl_email_status = widgets.HTML(
            value=initial_email_status,
            layout=widgets.Layout(margin="4px 0 0 10px"),
        )

        def on_email_change(change):
            val = change["new"].strip()
            if not val:
                self.lbl_email_status.value = "<span style='color: #d32f2f; font-size: 11px;'>Email required for Wikimedia User-Agent compliance</span>"
            elif is_valid_email(val):
                self.lbl_email_status.value = "<span style='color: #2e7d32; font-size: 11px; font-weight: bold;'>Valid email address</span>"
            else:
                self.lbl_email_status.value = "<span style='color: #d32f2f; font-size: 11px;'>Invalid email syntax (e.g. user@domain.com)</span>"

        self.txt_contact_email.observe(on_email_change, names="value")

        def on_clear_cache_clicked(_):
            if self.linker is not None and getattr(self.linker, "mcp_client", None) is not None:
                cleared = self.linker.mcp_client.clear_cache()
            else:
                client = WikidataMCPClient(
                    mcp_endpoint=self.txt_mcp_endpoint.value.strip(),
                    contact_email=self.txt_contact_email.value.strip() or "researcher@example.org",
                )
                try:
                    cleared = client.clear_cache()
                finally:
                    client.close()
            self.lbl_cache_status.value = f"<span style='color: #2e7d32; font-weight: bold;'>Cleared {cleared} cache records.</span>"

        self.btn_clear_cache.on_click(on_clear_cache_clicked)

        # 3. live debugging and logging controls.
        self.chk_debug_ui = widgets.Checkbox(
            value=self.debug_ui,
            description="Enable live terminal",
            indent=False,
            layout=widgets.Layout(width="220px"),
        )
        self.chk_debug_to_log = widgets.Checkbox(
            value=self.debug_to_log,
            description="Write run to log file",
            indent=False,
            layout=widgets.Layout(width="220px"),
        )

        def on_debug_ui_toggle(change):
            self.debug_ui = change["new"]
            if self.debugger:
                self.debugger.set_debug_ui(change["new"])

        def on_debug_to_log_toggle(change):
            self.debug_to_log = change["new"]
            if self.debugger:
                self.debugger.set_debug_to_log(change["new"])

        self.chk_debug_ui.observe(on_debug_ui_toggle, names="value")
        self.chk_debug_to_log.observe(on_debug_to_log_toggle, names="value")

        debug_box = widgets.VBox([
            widgets.HBox([self.chk_debug_ui, self.chk_debug_to_log]),
            widgets.HTML("<span style='color: #757575; font-size: 11px;'>Live terminal window shows real-time execution with color coded subtasks and dual timers ([Total:xx | Step:xx]). Run logs are saved to log-wikidata_mcp_YYYYMMDD_HHMMSS.txt when enabled.</span>"),
        ])

        # assemble settings accordion.
        model_box = widgets.VBox([
            widgets.HBox([self.dd_device, self.txt_doc_language]),
            widgets.HBox([self.txt_extraction_model, self.txt_gemini_model]),
            widgets.HBox([self.txt_hf_model, self.dd_num_gpus]),
            widgets.HBox([self.chk_4bit, self.chk_8bit, self.chk_trust_remote_code, self.chk_enable_thinking]),
            widgets.HBox([self.txt_contact_email, self.lbl_email_status]),
        ])
        mcp_box = widgets.VBox([
            widgets.HBox([self.txt_mcp_endpoint, self.dd_mcp_mode]),
            widgets.HBox([self.slider_agent_steps, self.chk_sparql_verif, self.chk_contextual_search]),
            widgets.HBox([self.dd_clustering_mode, self.slider_max_candidates]),
            widgets.HBox([self.slider_temperature, widgets.HBox([self.btn_clear_cache, self.lbl_cache_status])]),
        ])
        settings_accordion = widgets.Accordion(
            children=[model_box, mcp_box, debug_box],
            layout=widgets.Layout(width="100%", margin="0 0 15px 0"),
        )
        settings_accordion.set_title(0, "Model & backend configuration")
        settings_accordion.set_title(1, "Wikidata MCP server & agent settings")
        settings_accordion.set_title(2, "Live terminal debugger & logging")
        settings_accordion.selected_index = None

        # 4. input text widgets.
        self.chk_self_detect = widgets.Checkbox(
            value=False,
            description="Model self-detection (extract mentions automatically without tags)",
            indent=False,
            layout=widgets.Layout(width="auto", margin="0 15px 0 0"),
        )
        self.chk_per = widgets.Checkbox(value=True, description="People (PER)", indent=False, layout=widgets.Layout(width="auto", margin="0 10px 0 0"))
        self.chk_loc = widgets.Checkbox(value=True, description="Places (LOC)", indent=False, layout=widgets.Layout(width="auto", margin="0 10px 0 0"))
        self.chk_grp = widgets.Checkbox(value=True, description="Groups (GRP)", indent=False, layout=widgets.Layout(width="auto", margin="0 10px 0 0"))
        self.box_categories = widgets.HBox([self.chk_per, self.chk_loc, self.chk_grp], layout=widgets.Layout(display="none"))

        # modular NER plugin interactive controls.
        self.dd_ner_engine = widgets.Dropdown(
            options=[
                ("Auto (language-routed)", "Auto (language-routed)"),
                ("spaCy (installed language model)", "spaCy"),
                ("GLiNER: zero-shot multilingual", "GLiNER"),
                ("XLM-RoBERTa / WikiNeural", "XLM-RoBERTa / WikiNeural"),
                ("Historical BERT (HIPE multilingual)", "Historical BERT (HIPE)"),
                ("LatinCy (Latin)", "LatinCy"),
                ("Greek BERT / GLiNER", "Greek NER"),
                ("Qwen2.5 (Local fallback)", "Qwen2.5 (Local fallback)"),
                ("Gemini (Cloud fallback)", "Gemini (Cloud fallback)"),
            ],
            value="Auto (language-routed)",
            description="NER engine:",
            style=label_style,
            layout=widgets.Layout(width="380px"),
        )
        self.dd_ner_language = widgets.Dropdown(
            options=[
                ("Auto-detect", "auto"),
                ("Latin (la)", "la"),
                ("Greek (grc/el)", "grc"),
                ("German (de)", "de"),
                ("French (fr)", "fr"),
                ("Dutch (nl)", "nl"),
                ("English (en)", "en"),
                ("Italian (it)", "it"),
                ("Spanish (es)", "es"),
                ("Portuguese (pt)", "pt"),
                ("Polish (pl)", "pl"),
                ("Russian (ru)", "ru"),
            ],
            value="auto",
            description="NER language:",
            style=label_style,
            layout=widgets.Layout(width="280px"),
        )
        self.slider_ner_threshold = widgets.FloatSlider(
            value=0.45,
            min=0.05,
            max=0.95,
            step=0.05,
            description="NER threshold:",
            style=label_style,
            layout=widgets.Layout(width="380px"),
        )
        self.chk_batch_grouping = widgets.Checkbox(
            value=True,
            description="Language-grouped batch execution",
            indent=False,
            layout=widgets.Layout(width="280px"),
        )
        self.lbl_ner_status = widgets.HTML(
            value="<span style='color: #555; font-size: 12px;'>NER ready</span>",
            layout=widgets.Layout(margin="4px 0 0 10px"),
        )
        self.html_ner_fallback_notice = widgets.HTML(
            value="",
            layout=widgets.Layout(display="none", margin="6px 0 2px 0"),
        )
        self.dd_spacy_install_model = widgets.Dropdown(
            options=[],
            description="spaCy model:",
            style=label_style,
            layout=widgets.Layout(width="340px"),
        )
        self.btn_install_spacy_model = widgets.Button(
            description="Install spaCy model",
            button_style="warning",
            icon="download",
            layout=widgets.Layout(width="180px", margin="0 8px 0 8px"),
        )
        self.lbl_spacy_install_status = widgets.HTML(
            value="",
            layout=widgets.Layout(margin="4px 0 0 6px"),
        )
        self.box_spacy_install = widgets.HBox(
            [self.dd_spacy_install_model, self.btn_install_spacy_model, self.lbl_spacy_install_status],
            layout=widgets.Layout(display="none", align_items="center", margin="4px 0 2px 0"),
        )
        self.btn_install_spacy_model.on_click(self._on_install_spacy_model)
        self.box_ner_controls = widgets.VBox([
            widgets.HBox([self.dd_ner_engine, self.dd_ner_language]),
            widgets.HBox([self.slider_ner_threshold, self.chk_batch_grouping, self.lbl_ner_status]),
            self.html_ner_fallback_notice,
            self.box_spacy_install,
        ], layout=widgets.Layout(display="none", margin="6px 0 8px 0", padding="8px", border="1px dashed #cfd8dc", border_radius="6px"))

        def on_self_detect_toggle(change):
            disp = "flex" if change["new"] else "none"
            self.box_categories.layout.display = disp
            self.box_ner_controls.layout.display = "block" if change["new"] else "none"

        self.chk_self_detect.observe(on_self_detect_toggle, names="value")

        self.txt_input = widgets.Textarea(
            value="",
            placeholder="Enter or paste text here (contains <START>mention<END> tags, or check 'Model self-detection' below)...",
            description="Document text:",
            style=label_style,
            layout=widgets.Layout(width="100%", height="160px"),
        )

        # 5. execution controls.
        self.btn_run = widgets.Button(
            description="Link document via MCP",
            button_style="primary",
            icon="play",
            layout=widgets.Layout(width="240px", height="38px"),
        )
        self.out_status = widgets.HTML(value="", layout=widgets.Layout(margin="6px 0 0 15px"))

        # 6. output display tabs.
        self.out_visual = widgets.HTML(value="<div style='color: #757575; padding: 15px;'>Run entity linking to view the interactive document.</div>")
        self.out_clusters = widgets.HTML(value="<div style='color: #757575; padding: 15px;'>Formed entity clusters and model reasoning will appear here.</div>")
        self.out_tools = widgets.HTML(value="<div style='color: #757575; padding: 15px;'>Wikidata MCP tool calls and SPARQL logs will appear here.</div>")
        self.txt_out_embedded = widgets.Textarea(value="", layout=widgets.Layout(width="100%", height="260px"))
        self.txt_out_json = widgets.Textarea(value="", layout=widgets.Layout(width="100%", height="260px"))

        # batch processing tab widgets.
        self.txt_batch_in = widgets.Text(placeholder="Path to directory or .tsv/.txt file", description="Input path:", style=label_style, layout=widgets.Layout(width="480px"))
        self.txt_batch_out = widgets.Text(placeholder="Output directory path", description="Output path:", style=label_style, layout=widgets.Layout(width="480px"))
        self.dd_batch_format = widgets.Dropdown(options=["json", "reasoned_txt", "embedded", "list", "detailed"], value="json", description="Output format:", style=label_style, layout=widgets.Layout(width="300px"))
        self.btn_run_batch = widgets.Button(description="Run batch processing", button_style="info", icon="folder-open", layout=widgets.Layout(width="220px"))
        self.lbl_batch_status = widgets.HTML(value="", layout=widgets.Layout(margin="8px 0"))

        batch_box = widgets.VBox([
            widgets.HTML("<p style='font-size: 13px; color: #555;'>Process all files in a folder or run inference on a single file on disk.</p>"),
            self.txt_batch_in,
            self.txt_batch_out,
            self.dd_batch_format,
            self.btn_run_batch,
            self.lbl_batch_status,
        ], layout=widgets.Layout(padding="15px"))

        self.tabs_output = widgets.Tab(
            children=[self.out_visual, self.out_clusters, self.out_tools, self.txt_out_embedded, self.txt_out_json, batch_box],
            layout=widgets.Layout(width="100%", margin="12px 0 0 0"),
        )
        self.tabs_output.set_title(0, "Interactive visualizer")
        self.tabs_output.set_title(1, "Clusters & reasoning")
        self.tabs_output.set_title(2, "MCP tool log & SPARQL")
        self.tabs_output.set_title(3, "Reconstructed text")
        self.tabs_output.set_title(4, "Raw JSON")
        self.tabs_output.set_title(5, "Batch processing")

        self.btn_run.on_click(self._on_run_linking)
        self.btn_run_batch.on_click(self._on_run_batch)

        header_html = widgets.HTML(
            "<div style='border-bottom: 2px solid #1a73e8; padding-bottom: 8px; margin-bottom: 12px;'>"
            "<h2 style='margin: 0; color: #1a73e8;'>Wikidata Model Context Protocol (MCP) entity linking studio</h2>"
            "<p style='margin: 4px 0 0 0; color: #555; font-size: 13px;'>Live Wikidata MCP workflow with standardized multi-model prompt dispatcher, context-aware Wikidata MCP querying, prominence-aware reranking, and model-gated thinking controls.</p>"
            "</div>"
        )
        input_box = widgets.VBox([
            widgets.HBox([self.chk_self_detect, self.box_categories]),
            self.box_ner_controls,
            self.txt_input,
            widgets.HBox([self.btn_run, self.out_status]),
        ])
        terminal_widget = self.debugger.get_widget() if self.debugger else widgets.HTML()
        self.main_container = widgets.VBox([
            header_html,
            settings_accordion,
            input_box,
            terminal_widget,
            self.tabs_output,
        ], layout=widgets.Layout(padding="12px"))

    def _get_or_create_linker(self) -> GPTEntityLinker:
        """Instantiate or reconfigure the GPTEntityLinker instance based on current widget values."""
        current_cfg = {
            "device": self.dd_device.value,
            "num_gpus": int(self.dd_num_gpus.value) if hasattr(self, "dd_num_gpus") else 1,
            "extraction_model": self.txt_extraction_model.value.strip() if self.dd_device.value == "Google AI Studio (Gemini)" else None,
            "gemini_model": self.txt_gemini_model.value.strip() if self.dd_device.value == "Google AI Studio (Gemini)" else None,
            "hf_model": self.txt_hf_model.value.strip(),
            "load_in_4bit": self.chk_4bit.value,
            "load_in_8bit": self.chk_8bit.value,
            "trust_remote_code": self.chk_trust_remote_code.value,
            "enable_thinking": self.chk_enable_thinking.value and not self.chk_enable_thinking.disabled,
            "mcp_endpoint": self.txt_mcp_endpoint.value.strip(),
            "mcp_mode": self.dd_mcp_mode.value,
            "max_agent_steps": self.slider_agent_steps.value,
            "sparql_verif": self.chk_sparql_verif.value,
            "contextual_search": self.chk_contextual_search.value,
            "doc_language": self.txt_doc_language.value.strip() or "en",
            "clustering_mode": self.dd_clustering_mode.value,
            "max_candidates": self.slider_max_candidates.value,
            "temperature": self.slider_temperature.value,
            "contact_email": self.txt_contact_email.value.strip(),
            "ner_engine": self.dd_ner_engine.value if hasattr(self, "dd_ner_engine") else "Auto (language-routed)",
            "ner_language": self.dd_ner_language.value if hasattr(self, "dd_ner_language") else "auto",
            "ner_threshold": float(self.slider_ner_threshold.value) if hasattr(self, "slider_ner_threshold") else 0.45,
            "batch_grouping": self.chk_batch_grouping.value if hasattr(self, "chk_batch_grouping") else True,
            "ner_config": None,
            "debug_ui": self.chk_debug_ui.value,
            "debug_to_log": self.chk_debug_to_log.value,
        }

        if current_cfg["device"] in ("cuda", "auto"):
            setup_gpu_device(num_gpus=current_cfg["num_gpus"], debugger=self.debugger)

        model_keys = {"device", "num_gpus", "extraction_model", "gemini_model", "hf_model", "load_in_4bit", "load_in_8bit", "trust_remote_code"}
        needs_reload = (
            self.linker is None
            or self._last_config is None
            or any(current_cfg.get(k) != self._last_config.get(k) for k in model_keys)
        )

        if needs_reload:
            if self.linker is not None and hasattr(self.linker, "unload_hf_model"):
                self.linker.unload_hf_model()
            self.linker = GPTEntityLinker(
                model_name_or_path=current_cfg["hf_model"],
                device=current_cfg["device"],
                num_gpus=current_cfg["num_gpus"],
                gemini_model=current_cfg["gemini_model"],
                extraction_model=current_cfg["extraction_model"],
                mcp_endpoint=current_cfg["mcp_endpoint"],
                mcp_mode=current_cfg["mcp_mode"],
                max_agent_steps=current_cfg["max_agent_steps"],
                sparql_verification=current_cfg["sparql_verif"],
                contextual_search=current_cfg["contextual_search"],
                load_in_4bit=current_cfg["load_in_4bit"],
                load_in_8bit=current_cfg["load_in_8bit"],
                enable_thinking=current_cfg["enable_thinking"],
                doc_language=current_cfg["doc_language"],
                clustering_mode=current_cfg["clustering_mode"],
                max_candidates=current_cfg["max_candidates"],
                temperature=current_cfg["temperature"],
                contact_email=current_cfg["contact_email"],
                trust_remote_code=current_cfg["trust_remote_code"],
                ner_engine=current_cfg["ner_engine"],
                ner_language=current_cfg["ner_language"],
                ner_threshold=current_cfg["ner_threshold"],
                ner_config=current_cfg["ner_config"],
                batch_grouping=current_cfg["batch_grouping"],
                debugger=self.debugger,
                debug_ui=current_cfg["debug_ui"],
                debug_to_log=current_cfg["debug_to_log"],
            )
            self._last_config = current_cfg
        else:
            # apply runtime parameter updates in-place without model reload.
            self.linker.max_candidates = current_cfg["max_candidates"]
            self.linker.temperature = current_cfg["temperature"]
            self.linker.clustering_mode = current_cfg["clustering_mode"]
            self.linker.sparql_verification = current_cfg["sparql_verif"]
            self.linker.contextual_search = current_cfg["contextual_search"]
            self.linker._requested_enable_thinking = bool(current_cfg["enable_thinking"])
            self.linker.enable_thinking = self.linker.prompt_dispatcher.resolve_enable_thinking(
                requested=bool(current_cfg["enable_thinking"]),
                emit_warning=False,
            )
            self.linker.doc_language = current_cfg["doc_language"]
            self.linker.mcp_mode = current_cfg["mcp_mode"]
            self.linker.max_agent_steps = current_cfg["max_agent_steps"]
            self.linker.batch_grouping = current_cfg["batch_grouping"]
            self.linker.ner_threshold = current_cfg["ner_threshold"]
            self.linker.ner_engine = current_cfg["ner_engine"]
            self.linker.ner_language = current_cfg["ner_language"]
            if current_cfg["contact_email"] and current_cfg["contact_email"] != self.linker.contact_email:
                self.linker.contact_email = current_cfg["contact_email"]
                if getattr(self.linker, "mcp_client", None) is not None:
                    self.linker.mcp_client.user_agent = build_user_agent(current_cfg["contact_email"])
            if getattr(self.linker, "ner_pipeline", None) is not None:
                self.linker.ner_pipeline.default_engine = current_cfg["ner_engine"]
                self.linker.ner_pipeline.default_language = current_cfg["ner_language"]
                self.linker.ner_pipeline.min_confidence = current_cfg["ner_threshold"]
                if getattr(self.linker.ner_pipeline, "detector", None) is not None:
                    self.linker.ner_pipeline.detector.forced_language = (
                        None if current_cfg["ner_language"] == "auto" else current_cfg["ner_language"].strip().lower()
                    )
            self._last_config = current_cfg

        return self.linker

    def _update_ner_fallback_ui(
        self,
        detected_language: Optional[str],
        fallback_notice: Optional[str],
        recommended_spacy: Optional[List[str]] = None,
    ) -> None:
        """Display or clear UI fallback warnings and spaCy pipeline model installation options."""
        if not fallback_notice:
            self.lbl_ner_status.value = "<span style='color: #2e7d32; font-size: 12px;'>NER ready</span>"
            self.html_ner_fallback_notice.value = ""
            self.html_ner_fallback_notice.layout.display = "none"
            self.box_spacy_install.layout.display = "none"
            return

        lang_code = (detected_language or "").strip().lower()
        safe_notice = html.escape(fallback_notice)
        rec_models = list(recommended_spacy or get_recommended_spacy_models(lang_code))

        self.lbl_ner_status.value = "<span style='color: #e65100; font-size: 12px; font-weight: bold;'>Using generic multilingual NER</span>"
        self.html_ner_fallback_notice.value = (
            "<div style='background: #fff8e1; border-left: 4px solid #f57c00; padding: 8px 10px; "
            "border-radius: 4px; color: #4e342e; font-size: 12px;'>"
            f"<strong>NER fallback notice:</strong> {safe_notice}"
            "</div>"
        )
        self.html_ner_fallback_notice.layout.display = "block"

        if rec_models:
            self._fallback_spacy_language = lang_code
            self.dd_spacy_install_model.options = [(m, m) for m in rec_models]
            self.dd_spacy_install_model.value = rec_models[0]
            self.lbl_spacy_install_status.value = (
                f"<span style='color: #555; font-size: 11px;'>Manual command: <code>python -m spacy download {html.escape(rec_models[0])}</code></span>"
            )
            self.box_spacy_install.layout.display = "flex"
        else:
            self.box_spacy_install.layout.display = "none"

    def _on_install_spacy_model(self, _) -> None:
        """Attempt to install the selected spaCy pipeline model and register it for the detected language."""
        model_name = self.dd_spacy_install_model.value
        lang_code = getattr(self, "_fallback_spacy_language", None) or (
            self.linker.last_detected_language if self.linker else None
        ) or "en"
        if not model_name:
            return

        if not SPACY_AVAILABLE:
            self.lbl_spacy_install_status.value = (
                f"<span style='color: #d32f2f; font-size: 11px;'>"
                f"spaCy is not installed in this environment. Run manually: "
                f"<code>pip install spacy &amp;&amp; python -m spacy download {html.escape(model_name)}</code>"
                f"</span>"
            )
            if self.debugger:
                self.debugger.log_ner(
                    f"Cannot install spaCy model '{model_name}' automatically because 'spacy' is not installed. "
                    f"Run manually: pip install spacy && python -m spacy download {model_name}"
                )
            return

        if self.linker and getattr(self.linker, "ner_offline", False):
            self.lbl_spacy_install_status.value = (
                f"<span style='color: #e65100; font-size: 11px;'>"
                f"Offline mode is active. Install manually on a connected machine: "
                f"<code>python -m spacy download {html.escape(model_name)}</code>"
                f"</span>"
            )
            return

        self.btn_install_spacy_model.disabled = True
        self.lbl_spacy_install_status.value = (
            f"<span style='color: #1a73e8; font-size: 11px;'>Installing '{html.escape(model_name)}' for spaCy...</span>"
        )

        def install_worker():
            try:
                if self.debugger:
                    self.debugger.log_ner(f"Installing spaCy model '{model_name}' for language '{lang_code}'...")
                proc = subprocess.run(
                    [sys.executable, "-m", "spacy", "download", model_name],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                if proc.returncode == 0:
                    if self.linker and getattr(self.linker, "ner_pipeline", None) is not None:
                        self.linker.ner_pipeline.registry.register_spacy_model(lang_code, model_name)
                    self.lbl_spacy_install_status.value = (
                        f"<span style='color: #2e7d32; font-size: 11px; font-weight: bold;'>"
                        f"Installed '{html.escape(model_name)}' and registered it for '{html.escape(lang_code)}'. Re-run to use it."
                        f"</span>"
                    )
                    if self.debugger:
                        self.debugger.log_ner(f"Installed spaCy model '{model_name}' and registered route for '{lang_code}'.")
                else:
                    err_tail = (proc.stderr or proc.stdout or "Unknown error").strip().splitlines()[-1]
                    self.lbl_spacy_install_status.value = (
                        f"<span style='color: #d32f2f; font-size: 11px;'>"
                        f"Install failed ({html.escape(err_tail)}). Try manually: <code>python -m spacy download {html.escape(model_name)}</code>"
                        f"</span>"
                    )
                    if self.debugger:
                        self.debugger.log_error(f"Failed to install spaCy model '{model_name}': {err_tail}")
            except Exception as err:
                self.lbl_spacy_install_status.value = (
                    f"<span style='color: #d32f2f; font-size: 11px;'>Install error: {html.escape(str(err))}</span>"
                )
                if self.debugger:
                    self.debugger.log_error(f"Error installing spaCy model '{model_name}'", err)
            finally:
                self.btn_install_spacy_model.disabled = False

        threading.Thread(target=install_worker, daemon=True).start()

    def _on_run_linking(self, _):
        """Execute entity linking with current UI parameters and populate output tabs."""
        input_text = self.txt_input.value.strip()
        if not input_text:
            self.out_status.value = "<span style='color: #d32f2f;'>Please provide document text to link.</span>"
            return

        email_val = self.txt_contact_email.value.strip()
        if not is_valid_email(email_val):
            self.out_status.value = (
                "<span style='color: #d32f2f; font-weight: bold;'>"
                "Please enter a valid contact email in settings to comply with the Wikimedia Foundation User-Agent policy."
                "</span>"
            )
            return

        self.btn_run.disabled = True
        self.out_status.value = "<span style='color: #1a73e8; font-weight: bold;'>Linking document with Wikidata MCP tools & agent reasoning...</span>"

        def single_progress_cb(cur_c: int, tot_c: int, c_name: str):
            if tot_c > 0:
                self.out_status.value = f"<span style='color: #1a73e8; font-weight: 500;'>Performing NEL on extracted spans: ({cur_c} of {tot_c})</span>"
            elif c_name:
                self.out_status.value = f"<span style='color: #1a73e8; font-weight: 500;'>{c_name}</span>"

        def run_single_worker():
            try:
                if self.debugger:
                    self.debugger.set_debug_ui(self.chk_debug_ui.value)
                    self.debugger.set_debug_to_log(self.chk_debug_to_log.value)
                    self.debugger.start_session(
                        config=dict(self._last_config),
                        session_name="interactive_document_linking",
                    )
                linker = self._get_or_create_linker()
                categories = []
                if self.chk_per.value:
                    categories.append("PER")
                if self.chk_loc.value:
                    categories.append("LOC")
                if self.chk_grp.value:
                    categories.append("GRP")

                res_json = linker.link_entities(
                    query=input_text,
                    output_format="json",
                    self_detect=self.chk_self_detect.value,
                    entity_types=categories if self.chk_self_detect.value else None,
                    progress_callback=single_progress_cb,
                )

                self.out_visual.value = self._render_visual_html(res_json)
                self.out_clusters.value = self._render_clusters_html(res_json)
                self.out_tools.value = self._render_tools_html(res_json)
                self.txt_out_embedded.value = res_json.get("embedded_text", "")
                self.txt_out_json.value = json.dumps(res_json, indent=2, ensure_ascii=False)
                self._update_ner_fallback_ui(
                    detected_language=res_json.get("detected_language") or linker.last_detected_language,
                    fallback_notice=res_json.get("ner_fallback_notice") or linker.last_ner_fallback_notice,
                    recommended_spacy=res_json.get("recommended_spacy_models") or linker.last_recommended_spacy_models,
                )

                self.out_status.value = (
                    f"<span style='color: #2e7d32; font-weight: bold;'>"
                    f"Completed: {res_json.get('total_entities', 0)} mentions resolved into "
                    f"{len(res_json.get('clusters', []))} entity cluster(s) via Wikidata MCP."
                    f"</span>"
                )
            except Exception as err:
                logger.error(f"Error during interactive entity linking: {err}")
                if self.debugger:
                    self.debugger.log_error("Error occurred during interactive document linking", err)
                self.out_status.value = f"<span style='color: #d32f2f; font-weight: bold;'>Error: {err}</span>"
            finally:
                if self.debugger:
                    self.debugger.close_session()
                self.btn_run.disabled = False

        threading.Thread(target=run_single_worker, daemon=True).start()

    def _on_run_batch(self, _):
        """Execute bulk file or directory linking."""
        in_path = self.txt_batch_in.value.strip()
        out_path = self.txt_batch_out.value.strip()
        if not in_path:
            self.lbl_batch_status.value = "<span style='color: #d32f2f;'>Please specify an input path.</span>"
            return

        email_val = self.txt_contact_email.value.strip()
        if not is_valid_email(email_val):
            self.lbl_batch_status.value = (
                "<span style='color: #d32f2f; font-weight: bold;'>"
                "Please enter a valid contact email in configuration settings to comply with the Wikimedia Foundation User-Agent policy."
                "</span>"
            )
            return

        p = Path(in_path)
        if not p.exists():
            self.lbl_batch_status.value = f"<span style='color: #d32f2f;'>Input path not found: {in_path}</span>"
            return

        self.btn_run_batch.disabled = True
        self.lbl_batch_status.value = "<span style='color: #1a73e8;'>Running batch entity linking via MCP...</span>"

        def run_batch_worker():
            try:
                if self.debugger:
                    self.debugger.set_debug_ui(self.chk_debug_ui.value)
                    self.debugger.set_debug_to_log(self.chk_debug_to_log.value)
                    self.debugger.start_session(
                        config=dict(self._last_config),
                        session_name=f"batch_linking_{Path(in_path).name}",
                    )
                linker = self._get_or_create_linker()
                fmt = self.dd_batch_format.value
                categories = []
                if self.chk_per.value:
                    categories.append("PER")
                if self.chk_loc.value:
                    categories.append("LOC")
                if self.chk_grp.value:
                    categories.append("GRP")

                def batch_progress_cb(status_text: str):
                    self.lbl_batch_status.value = f"<span style='color: #1a73e8; font-weight: 500;'>{status_text}</span>"

                if p.is_dir():
                    target_out = out_path or "output_wikidata_mcp"
                    summary = linker.link_directory(
                        input_dir=p,
                        output_dir=target_out,
                        output_format=fmt,
                        self_detect=self.chk_self_detect.value,
                        entity_types=categories if self.chk_self_detect.value else None,
                        progress_callback=batch_progress_cb,
                    )
                    self.lbl_batch_status.value = (
                        f"<span style='color: #2e7d32; font-weight: bold;'>"
                        f"Directory processed: {summary['processed']} succeeded, {summary['skipped']} skipped, {summary['failed']} failed."
                        f"</span>"
                    )
                    self._update_ner_fallback_ui(
                        detected_language=linker.last_detected_language,
                        fallback_notice=linker.last_ner_fallback_notice,
                        recommended_spacy=linker.last_recommended_spacy_models,
                    )
                else:
                    target_out = out_path or None
                    def single_file_cluster_cb(cur_c: int, tot_c: int, c_name: str):
                        if tot_c > 0:
                            self.lbl_batch_status.value = f"<span style='color: #1a73e8; font-weight: 500;'>Performing NEL on extracted spans: ({cur_c} of {tot_c})</span>"
                        elif c_name:
                            self.lbl_batch_status.value = f"<span style='color: #1a73e8; font-weight: 500;'>{c_name}</span>"

                    linker.link_file(
                        input_file_path=p,
                        output_file_path=target_out,
                        output_format=fmt,
                        self_detect=self.chk_self_detect.value,
                        entity_types=categories if self.chk_self_detect.value else None,
                        progress_callback=single_file_cluster_cb,
                    )
                    self.lbl_batch_status.value = "<span style='color: #2e7d32; font-weight: bold;'>File successfully processed.</span>"
                    self._update_ner_fallback_ui(
                        detected_language=linker.last_detected_language,
                        fallback_notice=linker.last_ner_fallback_notice,
                        recommended_spacy=linker.last_recommended_spacy_models,
                    )
            except Exception as err:
                logger.error(f"Error during batch linking: {err}")
                if self.debugger:
                    self.debugger.log_error("Error occurred during batch linking", err)
                self.lbl_batch_status.value = f"<span style='color: #d32f2f;'>Batch error: {err}</span>"
            finally:
                if self.debugger:
                    self.debugger.close_session()
                self.btn_run_batch.disabled = False

        threading.Thread(target=run_batch_worker, daemon=True).start()

    @staticmethod
    def _render_visual_html(res: Dict[str, Any]) -> str:
        """Render interactive HTML badges with clickable Wikidata links for resolved entities."""
        text = res.get("original_text", "")
        entities = sorted(res.get("entities", []), key=lambda x: x.get("start_char", 0), reverse=True)

        html_out = text
        for ent in entities:
            s = ent.get("start_char", 0)
            e = ent.get("end_char", 0)
            m = ent.get("mention", "")
            qid = ent.get("entity_id", "NIL")
            etype = ent.get("type", "")
            cname = ent.get("canonical_name", m)

            type_badge = f"<span style='background: #e0e0e0; color: #333; font-size: 10px; border-radius: 3px; padding: 1px 4px; margin-right: 3px;'>{etype}</span>" if etype else ""
            if qid != "NIL":
                link_url = f"https://www.wikidata.org/wiki/{qid}"
                badge = (
                    f"<a href='{link_url}' target='_blank' style='background: #1a73e8; color: white; padding: 2px 7px; "
                    f"border-radius: 4px; text-decoration: none; font-size: 13px; font-weight: 500; margin: 0 2px;' "
                    f"title='Resolved: {cname} -> {qid}'>{type_badge}{m} <strong>[{qid}]</strong></a>"
                )
            else:
                badge = f"<span style='background: #757575; color: white; padding: 2px 7px; border-radius: 4px; font-size: 13px; margin: 0 2px;'>{type_badge}{m} [NIL]</span>"

            html_out = html_out[:s] + badge + html_out[e:]

        return (
            f"<div style='font-family: sans-serif; line-height: 2.0; font-size: 14px; background: #fafafa; padding: 18px; border: 1px solid #e0e0e0; border-radius: 8px;'>"
            f"{html_out.replace(chr(10), '<br/>')}"
            f"</div>"
        )

    @staticmethod
    def _render_clusters_html(res: Dict[str, Any]) -> str:
        """Render HTML cards displaying clusters, canonical names, variants, and model reasoning."""
        clusters = res.get("clusters", [])
        if not clusters:
            return "<div style='color: #757575; padding: 15px;'>No entity clusters found.</div>"

        cards = []
        for cl in clusters:
            cid = cl.get("cluster_id", 0)
            cname = cl.get("canonical_name", "")
            etype = cl.get("entity_type", "")
            qid = cl.get("selected_entity_id", "NIL")
            reasoning = cl.get("reasoning", "")
            variants = ", ".join(cl.get("raw_mentions", []))

            qid_badge = f"<a href='https://www.wikidata.org/wiki/{qid}' target='_blank' style='color: #1a73e8; font-weight: bold;'>{qid}</a>" if qid != "NIL" else "<span style='color: #757575;'>NIL</span>"
            card = f"""
            <div style='background: white; border: 1px solid #ddd; border-left: 5px solid #1a73e8; border-radius: 6px; padding: 14px; margin-bottom: 12px; font-family: sans-serif;'>
                <div style='display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #eee; padding-bottom: 6px; margin-bottom: 8px;'>
                    <h4 style='margin: 0; color: #202124;'>Cluster #{cid}: {cname} <span style='font-size: 11px; background: #e8f0fe; color: #1a73e8; padding: 2px 6px; border-radius: 3px;'>{etype}</span></h4>
                    <span style='font-size: 14px;'>Target Q-ID: {qid_badge}</span>
                </div>
                <div style='font-size: 12px; color: #5f6368; margin-bottom: 6px;'><strong>Surface variants:</strong> {variants}</div>
                <div style='font-size: 13px; color: #3c4043; line-height: 1.5; background: #f8f9fa; padding: 8px; border-radius: 4px;'><strong>Reasoning:</strong><br/>{reasoning.replace(chr(10), '<br/>')}</div>
            </div>
            """
            cards.append(card)

        return "".join(cards)

    @staticmethod
    def _render_tools_html(res: Dict[str, Any]) -> str:
        """Render HTML log of all Wikidata MCP tool calls and SPARQL queries executed."""
        clusters = res.get("clusters", [])
        has_tools = False
        html_parts = ["<div style='font-family: sans-serif; padding: 10px;'>"]

        for cl in clusters:
            logs = cl.get("tool_calls_log", [])
            if logs:
                has_tools = True
                html_parts.append(f"<h4 style='margin: 10px 0 6px 0; color: #1a73e8;'>Cluster #{cl.get('cluster_id')}: {cl.get('canonical_name')}</h4>")
                for tc in logs:
                    t_name = tc.get("tool", "")
                    t_args = json.dumps(tc.get("args", {}), ensure_ascii=False)
                    t_res = tc.get("result_summary", "")
                    html_parts.append(
                        f"<div style='background: #f1f3f4; border-radius: 4px; padding: 8px; margin-bottom: 6px; font-size: 12px;'>"
                        f"<strong>Step {tc.get('step')}: <code>{t_name}</code></strong><br/>"
                        f"<em>Arguments:</em> <code>{t_args}</code><br/>"
                        f"<em>Result excerpt:</em> <span style='color: #444;'>{t_res}</span>"
                        f"</div>"
                    )

        html_parts.append("</div>")
        if not has_tools:
            return "<div style='color: #757575; padding: 15px;'>No tool calls recorded (guided mode without dynamic tools).</div>"
        return "".join(html_parts)

    def render(self) -> widgets.VBox:
        """Return the root widget container for display."""
        return self.main_container

    def run(self):
        """Display the complete interactive entity linking interface."""
        display(self.main_container)


def launch_ui() -> WikidataMCPEntityLinkerUI:
    """Convenience function to instantiate and launch the live Wikidata MCP interactive entity linking studio."""
    app = WikidataMCPEntityLinkerUI()
    app.run()
    return app


if __name__ == "__main__":
    cli_main()
