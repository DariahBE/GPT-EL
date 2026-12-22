import argparse
from collections import defaultdict
import concurrent.futures
import html
import json
import logging
import math
import os
import re
import subprocess
import sys
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from utilities import gemini_client

try:
    from utilities import gpu_manager
    GPU_MANAGER_AVAILABLE = True
except ImportError:
    GPU_MANAGER_AVAILABLE = False

# early GPU isolation hook: select and export CUDA_VISIBLE_DEVICES before PyTorch or transformers load.
if GPU_MANAGER_AVAILABLE and "CUDA_VISIBLE_DEVICES" not in os.environ:
    try:
        _pre_parser = argparse.ArgumentParser(add_help=False)
        _pre_parser.add_argument("--device", type=str, default="cuda")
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

# default prompt instructions.
DEFAULT_SYSTEM_INSTRUCTION = (
    "You are an expert entity linking system. Your task is to disambiguate an entity mention inside a given context. "
    "Examine the sentence context, compare it with each candidate's description, known aliases, and synthesized knowledge base summary, "
    "and determine which entity ID is the most accurate match. "
    "Provide brief reasoning and then state the chosen entity ID exactly inside <SELECTED_ID>...</SELECTED_ID> tags."
)

DEFAULT_USER_CONTENT_TEMPLATE = (
    "Context: {context}\n"
    "Target mention: \"{mention}\"\n\n"
    "Candidate list:\n"
    "{candidates}\n\n"
    "Instructions:\n"
    "1. Read the context carefully.\n"
    "2. Cross-reference the facts mentioned in the context with the details in each candidate's summary and description.\n"
    "3. Discard candidates whose domain, era, location, or biographical facts contradict the context.\n"
    "4. Provide your concise reasoning.\n"
    "5. Output the single best entity ID in this format: <SELECTED_ID>QXXXXXX</SELECTED_ID>. If none match, output <SELECTED_ID>NIL</SELECTED_ID>."
)


def sanitize_model_name(model_name_or_path: str) -> str:
    """Convert a model name or path into a clean filesystem-friendly string."""
    if not model_name_or_path:
        return ""
    name = Path(model_name_or_path).name if "/" in model_name_or_path or "\\" in model_name_or_path else model_name_or_path
    clean_name = re.sub(r"[^\w\-\.]", "_", name)
    return clean_name.lower()


@dataclass
class CandidateEntity:
    """Class representing an entity candidate retrieved from the index and knowledge base."""

    entity_id: str
    desc: str
    aliases: List[str]
    freq: int
    kb_content: str = ""
    match_score: float = 0.0


def fast_token_damerau_levenshtein(m_tok: str, a_tok: str) -> float:
    """Compute normalized Damerau-Levenshtein similarity between two tokens with prefix abbreviation awareness."""
    if m_tok == a_tok:
        return 1.0

    len_m, len_a = len(m_tok), len(a_tok)

    # 1- or 2-character prefix abbreviation expansion (e.g. 'm' -> 'marcus', 'ti' -> 'tiberius', 'ch' -> 'charles', 'st' -> 'saint')
    if (len_m in (1, 2) and len_a >= len_m + 2 and a_tok.startswith(m_tok)) or \
       (len_a in (1, 2) and len_m >= len_a + 2 and m_tok.startswith(a_tok)):
        return 0.95

    # root prefix match (e.g. 'caesarem' starts with 'caesar', 'romam' starts with 'roma')
    if (len_m >= 4 and len_a >= 4) and (abs(len_m - len_a) <= 3):
        if m_tok.startswith(a_tok) or a_tok.startswith(m_tok):
            return 0.90

    max_len = max(len_m, len_a)
    if max_len == 0:
        return 1.0
    if abs(len_m - len_a) > 4:
        return 0.0

    d: Dict[Tuple[int, int], int] = {}
    for i in range(-1, len_m + 1):
        d[(i, -1)] = i + 1
    for j in range(-1, len_a + 1):
        d[(-1, j)] = j + 1

    for i in range(len_m):
        for j in range(len_a):
            cost = 0 if m_tok[i] == a_tok[j] else 1
            d[(i, j)] = min(
                d[(i - 1, j)] + 1,
                d[(i, j - 1)] + 1,
                d[(i - 1, j - 1)] + cost,
            )
            if i > 0 and j > 0 and m_tok[i] == a_tok[j - 1] and m_tok[i - 1] == a_tok[j]:
                d[(i, j)] = min(d[(i, j)], d[(i - 2, j - 2)] + 1)

    dist = d[(len_m - 1, len_a - 1)]
    return max(0.0, 1.0 - (dist / max_len))


def infer_entity_type_from_desc(desc: str) -> str:
    """Infer high-level entity category (PER, LOC, GRP) from entity description."""
    if not desc:
        return "PER"
    d = desc.lower()
    per_keywords = (
        "pope", "bishop", "king", "emperor", "queen", "prince", "princess",
        "statesman", "politician", "scholar", "philosopher", "monk", "nun",
        "writer", "poet", "general", "saint", "martyr", "orator", "jurist",
        "physician", "sculptor", "painter", "architect", "consul", "praetor",
        "tribune", "noble", "governor", "son of", "daughter of", "father of",
        "mother of", "wife of", "brother of", "sister of", "ruler", "officer",
        "author", "historian", "disciple", "prefect", "cleric", "priest", "person"
    )
    loc_keywords = (
        "city", "town", "comune", "municipality", "village", "river", "mountain",
        "island", "lake", "province", "region", "fort", "site", "valley",
        "amphitheatre", "theatre", "temple", "building", "country", "place",
        "settlement", "castle", "church", "cathedral", "monastery", "basilica",
        "harbour", "harbor", "port", "district", "commune", "deme", "ruin", "statue"
    )
    grp_keywords = (
        "dynasty", "tribe", "people", "legion", "group", "order", "party",
        "organization", "army", "family", "house of", "clann", "clan"
    )
    if any(k in d for k in per_keywords):
        return "PER"
    if any(k in d for k in loc_keywords):
        return "LOC"
    if any(k in d for k in grp_keywords):
        return "GRP"
    return "PER"


# punctuation and clitic normalization regular expressions.
PUNCT_DASHES = re.compile(r"[\u002d\u2010\u2011\u2012\u2013\u2014\u2015\u2212_/]+")
PUNCT_APOSTROPHES = re.compile(r"['\u2018\u2019\u02bb\u02bc\u0060\u00b4\u0374]+")
PUNCT_GENERAL = re.compile(r"[^\w\s]")
CLITIC_RE = re.compile(r"(?:\b[a-zA-Z]['\u2019]|['\u2019][a-zA-Z]\b)")
HYPHEN_RE = re.compile(r"[\u002d\u2010\u2011\u2012\u2013\u2014\u2015\u2212_/]")

# Greek to Latin canonical transliteration table.
GREEK_TO_LATIN = {
    "α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e", "ζ": "z",
    "η": "e", "θ": "th", "ι": "i", "κ": "k", "λ": "l", "μ": "m",
    "ν": "n", "ξ": "x", "ο": "o", "π": "p", "ρ": "r", "σ": "s",
    "ς": "s", "τ": "t", "υ": "y", "φ": "ph", "χ": "ch", "ψ": "ps",
    "ω": "o",
}

# Cyrillic to Latin canonical transliteration table.
CYRILLIC_TO_LATIN = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e",
    "ё": "e", "ж": "zh", "з": "z", "и": "i", "й": "i", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "",
    "э": "e", "ю": "yu", "я": "ya", "є": "ye", "і": "i", "ї": "yi",
    "ґ": "g",
}

# common stop words ignored during description token indexing.
STOP_WORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "as", "is", "was", "were", "who", "which", "that"
}


class CandidateIndex:
    """Class to index entities from a JSON file and retrieve candidate matches using language-agnostic surface form matching."""

    def __init__(self, entities_path: Union[str, Path]):
        """Initialize the candidate index with an entities JSON file path."""
        self.entities_path = Path(entities_path)
        self.entities: List[Dict[str, Any]] = []
        self.exact_index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.normalized_index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.token_index: Dict[str, List[Tuple[Dict[str, Any], int, int]]] = defaultdict(list)
        self.ngram_index: Dict[str, List[str]] = defaultdict(list)
        self.desc_token_index: Dict[str, List[str]] = defaultdict(list)
        self.entity_map: Dict[str, Dict[str, Any]] = {}
        self.type_map: Dict[str, str] = {}
        self.ngram_idf: Dict[str, float] = {}
        self._load_entities()

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize surface text with Unicode NFKD decomposition, diacritic stripping, punctuation normalization, transliteration, and geminate consonant collapsing."""
        if not text:
            return ""
        decomposed = unicodedata.normalize("NFKD", text)
        stripped = "".join(c for c in decomposed if not unicodedata.combining(c)).lower()

        # punctuation handling: dashes and apostrophes converted to whitespace.
        stripped = PUNCT_DASHES.sub(" ", stripped)
        stripped = PUNCT_APOSTROPHES.sub(" ", stripped)

        # cross-script canonical transliteration for Greek and Cyrillic.
        if any("\u0370" <= c <= "\u03ff" or "\u1f00" <= c <= "\u1fff" for c in stripped):
            stripped = "".join(GREEK_TO_LATIN.get(c, c) for c in stripped)

        if any("\u0400" <= c <= "\u04ff" for c in stripped):
            stripped = "".join(CYRILLIC_TO_LATIN.get(c, c) for c in stripped)

        # classical orthography and geminate consonant collapsing.
        stripped = stripped.replace("v", "u").replace("j", "i")
        stripped = re.sub(r"([a-z])\1+", r"\1", stripped)

        # clean non-alphanumeric characters and collapse whitespace.
        cleaned = PUNCT_GENERAL.sub(" ", stripped)
        return re.sub(r"\s+", " ", cleaned).strip()

    @staticmethod
    def get_surface_variants(text: str) -> List[str]:
        """Generate normalized surface variants to accommodate hyphenated compounds and elision clitics."""
        variants = set()
        norm = CandidateIndex.normalize_text(text)
        if norm:
            variants.add(norm)
        if HYPHEN_RE.search(text):
            joined = CandidateIndex.normalize_text(HYPHEN_RE.sub("", text))
            if joined:
                variants.add(joined)
        if CLITIC_RE.search(text):
            stripped_clitic = CandidateIndex.normalize_text(CLITIC_RE.sub("", text))
            if stripped_clitic:
                variants.add(stripped_clitic)
        return list(variants)

    @staticmethod
    def get_char_ngrams(text: str, n: int = 3) -> List[str]:
        """Generate character n-grams with word boundary anchors."""
        norm = f"$${CandidateIndex.normalize_text(text)}$$"
        if len(norm) < n:
            return [norm]
        return [norm[i : i + n] for i in range(len(norm) - n + 1)]

    def _load_entities(self) -> None:
        """Load and index entities from the JSON file."""
        if not self.entities_path.exists():
            raise FileNotFoundError(f"Entities file not found at: {self.entities_path}")

        logger.info(f"Loading entities from {self.entities_path}")
        with open(self.entities_path, "r", encoding="utf-8") as file:
            self.entities = json.load(file)

        logger.info(f"Loaded {len(self.entities)} entities. Building language-agnostic surface index.")
        for item in self.entities:
            eid = item.get("entity_id", "")
            self.entity_map[eid] = item
            self.type_map[eid] = infer_entity_type_from_desc(item.get("desc", ""))

            # index description keywords for zero-surface fallback.
            desc = item.get("desc", "")
            if desc:
                norm_desc = self.normalize_text(desc)
                for tok in set(norm_desc.split()):
                    if len(tok) >= 4 and tok not in STOP_WORDS:
                        self.desc_token_index[tok].append(eid)

            aliases = item.get("aliases", [])
            for alias in aliases:
                # 1. exact raw string index.
                exact_key = alias.strip()
                if exact_key:
                    self.exact_index[exact_key].append(item)

                # 2. normalized string index across surface variants.
                variants = self.get_surface_variants(alias)
                for v in variants:
                    self.normalized_index[v].append(item)
                    words = v.split()
                    total_words = len(words)
                    for idx_w, w in enumerate(words):
                        self.token_index[w].append((item, idx_w, total_words))
                    for ng in set(self.get_char_ngrams(v, n=3)):
                        self.ngram_index[ng].append(eid)

        # precompute inverse document frequency (IDF) for 3-grams to prevent suffix dilution.
        num_entities = len(self.entities)
        for ng, eids in self.ngram_index.items():
            unique_eids = len(set(eids))
            self.ngram_idf[ng] = math.log((num_entities + 1) / (unique_eids + 1)) + 1.0

        logger.info(f"Language-agnostic index built with {len(self.ngram_idf)} 3-grams and {len(self.desc_token_index)} description tokens.")

    def find_candidates(
        self,
        mention: str,
        mention_type: Optional[str] = None,
        top_k: int = 5,
    ) -> List[CandidateEntity]:
        """Find the top-k candidate entities using language-agnostic surface form matching."""
        cleaned_mention = mention.strip()
        variants = self.get_surface_variants(cleaned_mention)
        if not variants:
            return []

        # Pass 1: candidate blocking across exact, normalized, token, IDF-weighted n-gram, and description indices.
        candidate_ids = set()

        # 1. exact raw alias matches.
        if cleaned_mention in self.exact_index:
            for item in self.exact_index[cleaned_mention]:
                candidate_ids.add(item["entity_id"])

        # 2. normalized variant matches and token-level index lookup.
        for v in variants:
            if v in self.normalized_index:
                for item in self.normalized_index[v]:
                    candidate_ids.add(item["entity_id"])

            words = v.split()
            for w in words:
                if len(w) > 1 and w in self.token_index:
                    for item, _, _ in self.token_index[w]:
                        candidate_ids.add(item["entity_id"])
                        if len(candidate_ids) > max(120, top_k * 4):
                            break
                elif len(w) == 1 and len(words) == 1 and w in self.token_index:
                    for item, _, _ in self.token_index[w]:
                        candidate_ids.add(item["entity_id"])

        # 3. IDF-weighted character n-gram blocking.
        if len(candidate_ids) < max(80, top_k * 3):
            all_ngrams = set()
            for v in variants:
                if len(v) >= 3:
                    all_ngrams.update(self.get_char_ngrams(v, n=3))

            idf_scores: Dict[str, float] = defaultdict(float)
            for ng in all_ngrams:
                w = self.ngram_idf.get(ng, 1.0)
                # de-duplicate entity IDs per n-gram to avoid alias repetition dilution.
                for eid in set(self.ngram_index.get(ng, [])):
                    idf_scores[eid] += w

            for eid, _ in sorted(idf_scores.items(), key=lambda x: x[1], reverse=True)[:80]:
                candidate_ids.add(eid)

        # 4. description inverted index fallback if candidate pool is empty.
        if not candidate_ids:
            for v in variants:
                for w in v.split():
                    if len(w) >= 4 and w in self.desc_token_index:
                        for eid in self.desc_token_index[w][:20]:
                            candidate_ids.add(eid)

        # Pass 2: token-aware Damerau-Levenshtein scoring on filtered candidates.
        scored_candidates: List[Tuple[Dict[str, Any], float]] = []
        primary_norm_m = self.normalize_text(cleaned_mention)
        m_words = primary_norm_m.split()

        for eid in candidate_ids:
            item = self.entity_map.get(eid)
            if not item:
                continue

            best_sim = 0.0
            for alias in item.get("aliases", []):
                alias_variants = self.get_surface_variants(alias)
                for norm_alias in alias_variants:
                    a_words = norm_alias.split()
                    if not a_words:
                        continue

                    # check exact equality across variants.
                    for m_var in variants:
                        if m_var == norm_alias:
                            best_sim = max(best_sim, 1.0)
                            break

                    # match each mention token to best corresponding alias token.
                    tok_scores = []
                    for mw in m_words:
                        best_tok_match = max([fast_token_damerau_levenshtein(mw, aw) for aw in a_words], default=0.0)
                        tok_scores.append(best_tok_match)

                    avg_tok_sim = sum(tok_scores) / len(tok_scores)

                    # single-word mention head-word bonus.
                    if len(m_words) == 1 and len(a_words) > 1 and (m_words[0] == a_words[-1] or m_words[0] == a_words[0]):
                        avg_tok_sim += 0.05

                    # alias coverage ratio: penalize aliases that have far more words than the mention.
                    cov_ratio = len(m_words) / len(a_words)
                    weighted_sim = avg_tok_sim * (0.80 + 0.20 * min(1.0, cov_ratio))

                    if weighted_sim > best_sim:
                        best_sim = weighted_sim

            # Pass 3: category consistency boost and frequency tie-breaker.
            if mention_type:
                etype = self.type_map.get(eid, "PER")
                if etype == mention_type:
                    best_sim += 0.05
                elif etype == "PER" and mention_type in ("LOC", "GRP"):
                    best_sim -= 0.15
                elif etype != "PER" and mention_type == "PER":
                    best_sim -= 0.15

            freq_boost = min(item.get("freq", 0), 20) * 0.002
            final_score = best_sim + freq_boost

            if best_sim >= 0.40:
                scored_candidates.append((item, final_score))

        # sort by match score descending, then entity frequency descending.
        scored_candidates.sort(key=lambda x: (round(x[1], 2), x[0].get("freq", 0)), reverse=True)

        results: List[CandidateEntity] = []
        for item, score in scored_candidates[:top_k]:
            results.append(
                CandidateEntity(
                    entity_id=item["entity_id"],
                    desc=item.get("desc", ""),
                    aliases=item.get("aliases", []),
                    freq=item.get("freq", 0),
                    match_score=min(1.0, max(0.0, score)),
                )
            )

        return results


class SummaryKnowledgeBaseLoader:
    """Class to load canonical summary.txt files from summaries/<model_name>/<knowledgebase_id>/ directories."""

    def __init__(
        self,
        summaries_base_path: Optional[Union[str, Path]] = "summaries",
        summary_model_name: Optional[str] = None,
        max_chars_per_summary: int = 4000,
    ):
        """Initialize the summary loader with a base directory and optional model subdirectory tag."""
        self.summaries_base_path = Path(summaries_base_path) if summaries_base_path else None
        self.summary_model_name = summary_model_name
        self.max_chars_per_summary = max_chars_per_summary

    def get_available_model_dirs(self) -> List[str]:
        """List all available model directories under the summaries base path."""
        if not self.summaries_base_path or not self.summaries_base_path.exists():
            return []
        model_dirs = []
        for entry in self.summaries_base_path.iterdir():
            if entry.is_dir() and not entry.name.startswith("Q"):
                model_dirs.append(entry.name)
        return sorted(model_dirs)

    def load_entity_summary(self, entity_id: str) -> str:
        """Load the summary.txt content for the specified entity ID."""
        if not self.summaries_base_path or not self.summaries_base_path.exists():
            return ""

        candidate_paths: List[Path] = []

        # 1. if summary_model_name is provided, check explicit and sanitized subdirectories.
        if self.summary_model_name:
            candidate_paths.append(self.summaries_base_path / self.summary_model_name / entity_id / "summary.txt")
            sanitized = sanitize_model_name(self.summary_model_name)
            if sanitized != self.summary_model_name:
                candidate_paths.append(self.summaries_base_path / sanitized / entity_id / "summary.txt")

        # 2. check if base path contains entity directory directly (e.g. summaries/<entity_id>/summary.txt).
        candidate_paths.append(self.summaries_base_path / entity_id / "summary.txt")

        # 3. test direct candidate paths.
        for path in candidate_paths:
            if path.is_file():
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as file:
                        content = file.read().strip()
                        if content:
                            if len(content) > self.max_chars_per_summary:
                                content = content[:self.max_chars_per_summary] + "... [truncated]"
                            return content
                except Exception as err:
                    logger.warning(f"Could not read summary file from {path}: {err}")

        # 4. fallback: search all model subdirectories under summaries_base_path.
        try:
            for sub_dir in self.summaries_base_path.iterdir():
                if sub_dir.is_dir():
                    fallback_file = sub_dir / entity_id / "summary.txt"
                    if fallback_file.is_file():
                        with open(fallback_file, "r", encoding="utf-8", errors="ignore") as file:
                            content = file.read().strip()
                            if content:
                                if len(content) > self.max_chars_per_summary:
                                    content = content[:self.max_chars_per_summary] + "... [truncated]"
                                return content
        except Exception as err:
            logger.warning(f"Error while scanning fallback summaries in {self.summaries_base_path}: {err}")

        return ""

    def load_entity_content(self, entity_id: str) -> str:
        """Alias method for backward compatibility."""
        return self.load_entity_summary(entity_id)


# alias for backward compatibility.
KnowledgeBaseLoader = SummaryKnowledgeBaseLoader


class GPTEntityLinker:
    """Main entity linking backend class using a local causal language model."""

    def __init__(
        self,
        entities_path: Union[str, Path] = "entities.json",
        summaries_base_path: Optional[Union[str, Path]] = "summaries",
        summary_model_name: Optional[str] = None,
        model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "Google AI Studio (Gemini)",
        num_gpus: int = 1,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        max_candidates: int = 5,
        max_chars_per_summary: int = 4000,
        context_window_chars: int = 1200,
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        enable_thinking: bool = False,
        prompt_config_path: Optional[Union[str, Path]] = None,
        kb_base_path: Optional[Union[str, Path]] = None,
        trust_remote_code: bool = False,
        system_instruction: Optional[str] = None,
        user_content_template: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        usage_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        enable_llm_zero_match_fallback: bool = True,
        doc_language: str = "auto",
        ner_engine: str = "Auto (language-routed)",
        ner_language: str = "auto",
        ner_threshold: float = 0.45,
        ner_config: Optional[str] = None,
        ner_offline: bool = False,
        batch_grouping: bool = True,
        debugger: Optional[Any] = None,
        debug_ui: bool = False,
        debug_to_log: bool = False,
    ):
        """Initialize the entity linker, candidate index, summary knowledge base loader, and reasoning engine."""
        self.entities_path = Path(entities_path)
        # support kb_base_path for backward compatibility if provided.
        resolved_summaries_path = kb_base_path if (kb_base_path and not summaries_base_path) else summaries_base_path
        self.summaries_base_path = Path(resolved_summaries_path) if resolved_summaries_path else None
        self.summary_model_name = summary_model_name
        self.model_name_or_path = model_name_or_path
        self.trust_remote_code = trust_remote_code
        self.max_candidates = max_candidates
        self.context_window_chars = context_window_chars
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self._requested_enable_thinking = bool(enable_thinking)
        self.enable_thinking = bool(enable_thinking)
        self.prompt_config_path = prompt_config_path
        self._last_prompt_used_chat_template = True
        self.system_instruction = system_instruction or DEFAULT_SYSTEM_INSTRUCTION
        self.user_content_template = user_content_template or DEFAULT_USER_CONTENT_TEMPLATE
        self.num_gpus = max(1, int(num_gpus))
        self.usage_callback = usage_callback
        self.enable_llm_zero_match_fallback = enable_llm_zero_match_fallback
        self.doc_language = doc_language
        self.ner_engine = ner_engine
        self.ner_language = ner_language
        self.ner_threshold = ner_threshold
        self.ner_config = ner_config
        self.ner_offline = ner_offline
        self.batch_grouping = batch_grouping
        self.last_detected_language: Optional[str] = None
        self.last_detector_backend: str = ""
        self.last_ner_fallback_notice: Optional[str] = None
        self.last_recommended_spacy_models: List[str] = []

        # initialize live debugging and terminal logging manager.
        if debugger is not None:
            self.debugger = debugger
        elif (debug_ui or debug_to_log) and DEBUGGER_AVAILABLE:
            self.debugger = EntityLinkerDebugger(version_tag="local_kb", debug_ui=debug_ui, debug_to_log=debug_to_log)
        else:
            self.debugger = None

        # resolve device and backend.
        clean_dev = str(device).strip()
        if "google" in clean_dev.lower() or "gemini" in clean_dev.lower() or clean_dev.lower() == "studio":
            self.backend = "gemini"
            self.device = "Google AI Studio (Gemini)"
        elif clean_dev.lower() == "cpu":
            self.backend = "local"
            self.device = "cpu"
        else:
            self.backend = "local"
            self.device = "cuda"

        # initialize candidate index and summary loader.
        self.index = CandidateIndex(self.entities_path)
        self.kb_loader = SummaryKnowledgeBaseLoader(
            summaries_base_path=self.summaries_base_path,
            summary_model_name=self.summary_model_name,
            max_chars_per_summary=max_chars_per_summary,
        )

        self.tokenizer = None
        self.model = None
        self.models_pool: List[Tuple[str, Any, Any]] = []

        if self.backend == "gemini":
            env_key, env_model, env_limit = gemini_client.get_gemini_config()
            self.gemini_api_key = gemini_api_key or env_key
            self.gemini_model = gemini_model or env_model or "gemini-2.5-flash"
            self.usage_tracker = gemini_client.UsageTracker(max_requests=env_limit)
            self.prompt_dispatcher = PromptDispatcher.from_model(
                model_name_or_path=self.gemini_model,
                backend="gemini",
                config_path=self.prompt_config_path,
            )
            self.enable_thinking = self.prompt_dispatcher.resolve_enable_thinking(
                requested=self._requested_enable_thinking,
                model_name_override=self.gemini_model,
                emit_warning=True,
                debugger=self.debugger,
            )
            self._thinking_warning_emitted = self._requested_enable_thinking and not self.enable_thinking
            logger.info(f"Initialized Google AI Studio backend with model: {self.gemini_model}")
            if getattr(self, "debugger", None):
                self.debugger.log_settings(f"Initialized Google AI Studio backend with model: {self.gemini_model}")
        else:
            self.gemini_api_key = None
            self.gemini_model = None
            self.usage_tracker = None
            self.prompt_dispatcher = PromptDispatcher.from_model(
                model_name_or_path=self.model_name_or_path,
                backend="huggingface",
                config_path=self.prompt_config_path,
            )
            self.enable_thinking = self.prompt_dispatcher.resolve_enable_thinking(
                requested=self._requested_enable_thinking,
                model_name_override=self.model_name_or_path,
                emit_warning=True,
                debugger=self.debugger,
            )
            self._thinking_warning_emitted = self._requested_enable_thinking and not self.enable_thinking
            self._init_model(load_in_4bit=load_in_4bit, load_in_8bit=load_in_8bit)

        # initialize modular NER pipeline when NER module is available.
        if NER_AVAILABLE:
            target_gpu = 0
            if self.device == "cuda" and GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_primary_gpu"):
                target_gpu = gpu_manager.get_primary_gpu()
            self.ner_pipeline = get_ner_pipeline(
                llm_generate_fn=self._generate_llm_text,
                engine=self.ner_engine,
                language=self.ner_language,
                min_confidence=self.ner_threshold,
                offline_mode=self.ner_offline,
                cache_dir=".cache",
                target_device=target_gpu if self.device == "cuda" else None,
            )
            if self.ner_config:
                try:
                    self.ner_pipeline.registry.load_config_file(self.ner_config)
                except Exception as err:
                    logger.warning(f"Could not load custom NER config '{self.ner_config}': {err}")
        else:
            self.ner_pipeline = None

    def _init_model(self, load_in_4bit: bool = False, load_in_8bit: bool = False) -> None:
        """Load the tokenizer and causal language model into memory."""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "The transformers and torch libraries are required to run local causal models. "
                "Install them via: pip install torch transformers accelerate bitsandbytes, "
                "or select 'Google AI Studio (Gemini)' as the device."
            )

        if self.device == "cuda":
            setup_gpu_device(num_gpus=self.num_gpus, debugger=getattr(self, "debugger", None))

        if getattr(self, "debugger", None):
            self.debugger.log_settings(f"Loading Hugging Face model and tokenizer: {self.model_name_or_path}")

        logger.info(f"Loading tokenizer for model: {self.model_name_or_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=self.trust_remote_code,
        )

        quantization_config = None
        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif load_in_8bit:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

        torch_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

        if self.device == "cuda" and self.num_gpus > 1 and torch.cuda.is_available():
            available_cnt = torch.cuda.device_count()
            actual_gpus = min(self.num_gpus, available_cnt)
            if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_selected_gpus"):
                selected_gpus = gpu_manager.get_selected_gpus()[:actual_gpus]
                if available_cnt <= len(selected_gpus):
                    device_indices = list(range(actual_gpus))
                else:
                    device_indices = selected_gpus
            else:
                device_indices = list(range(actual_gpus))

            logger.info(f"Initializing {actual_gpus} model replicas across available CUDA devices: {device_indices}.")
            self.models_pool = []
            for gpu_id in device_indices:
                dev_str = f"cuda:{gpu_id}"
                logger.info(f"Loading model replica onto {dev_str}...")
                tok = AutoTokenizer.from_pretrained(
                    self.model_name_or_path,
                    trust_remote_code=self.trust_remote_code,
                )
                m = AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path,
                    device_map={"": gpu_id} if (load_in_4bit or load_in_8bit) else dev_str,
                    torch_dtype=torch_dtype,
                    quantization_config=quantization_config,
                    trust_remote_code=self.trust_remote_code,
                )
                m.eval()
                self.models_pool.append((dev_str, tok, m))
            self.tokenizer = self.models_pool[0][1]
            self.model = self.models_pool[0][2]
        else:
            primary_idx = 0
            if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_primary_gpu"):
                try:
                    primary_idx = gpu_manager.get_primary_gpu()
                except Exception:
                    pass
            if torch.cuda.is_available() and torch.cuda.device_count() <= 1:
                primary_idx = 0

            target_dev_str = f"cuda:{primary_idx}" if (self.device == "cuda" and torch.cuda.is_available()) else self.device
            logger.info(f"Loading causal language model onto device {target_dev_str}.")
            if load_in_4bit or load_in_8bit:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path,
                    device_map={"": primary_idx} if (self.device == "cuda" and torch.cuda.is_available()) else None,
                    torch_dtype=torch_dtype,
                    quantization_config=quantization_config,
                    trust_remote_code=self.trust_remote_code,
                )
            elif self.device == "cuda" and torch.cuda.is_available():
                try:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name_or_path,
                        device_map={"": primary_idx},
                        torch_dtype=torch_dtype,
                        trust_remote_code=self.trust_remote_code,
                    )
                except Exception as err:
                    logger.info(f"Loading model directly onto cuda device: {err}")
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name_or_path,
                        torch_dtype=torch_dtype,
                        trust_remote_code=self.trust_remote_code,
                    ).to(target_dev_str)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path,
                    torch_dtype=torch_dtype,
                    trust_remote_code=self.trust_remote_code,
                )

            self.model.eval()
            self.models_pool = [(target_dev_str, self.tokenizer, self.model)]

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
        logger.info(
            f"Language model loaded (dispatcher family={self.prompt_dispatcher.profile.family}, "
            f"supports_thinking={self.prompt_dispatcher.profile.supports_thinking}, enable_thinking={self.enable_thinking})."
        )
        if getattr(self, "debugger", None):
            prof = self.prompt_dispatcher.profile
            self.debugger.log_settings(
                f"Prompt dispatcher profile: family={prof.family}, supports_thinking={prof.supports_thinking}, "
                f"enable_thinking={self.enable_thinking}"
            )

    def unload_hf_model(self) -> None:
        """Unload the language model and tokenizer replicas and release all allocated GPU memory."""
        if getattr(self, "models_pool", None):
            for dev_str, tok, m in self.models_pool:
                try:
                    from accelerate.hooks import remove_hook_from_submodules
                    remove_hook_from_submodules(m)
                except Exception:
                    pass
                try:
                    m.to("cpu")
                except Exception:
                    pass
            self.models_pool = []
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
        if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "release_gpu_memory"):
            gpu_manager.release_gpu_memory()
        elif TRANSFORMERS_AVAILABLE:
            import gc
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        logger.info("Unloaded language model and released GPU memory.")
        if getattr(self, "debugger", None):
            self.debugger.log_settings("Unloaded language model and released GPU memory.")

    @staticmethod
    def _extract_context_window(
        full_text: str,
        start_char: int,
        end_char: int,
        window_chars: int = 1200,
    ) -> str:
        """Extract a clean contextual window surrounding a mention for long documents."""
        if len(full_text) <= window_chars:
            return full_text

        half_window = window_chars // 2
        ctx_start = max(0, start_char - half_window)
        ctx_end = min(len(full_text), end_char + half_window)

        # align to nearest space or newline if possible to avoid partial words.
        if ctx_start > 0:
            space_pos = full_text.find(" ", ctx_start)
            if space_pos != -1 and space_pos < start_char:
                ctx_start = space_pos + 1

        if ctx_end < len(full_text):
            space_pos = full_text.rfind(" ", end_char, ctx_end)
            if space_pos != -1 and space_pos > end_char:
                ctx_end = space_pos

        snippet = full_text[ctx_start:ctx_end].strip()
        return snippet

    def _build_prompt(
        self,
        context_sentence: str,
        mention: str,
        candidates: List[CandidateEntity],
        system_instruction: Optional[str] = None,
        user_content_template: Optional[str] = None,
        mention_type: Optional[str] = None,
    ) -> str:
        """Construct a structured prompt instructing the model to compare facts and choose an entity ID."""
        candidate_blocks = []
        for idx, cand in enumerate(candidates, start=1):
            aliases_str = ", ".join(cand.aliases[:8]) if cand.aliases else "None"
            kb_str = f"\nKnowledge base summary:\n{cand.kb_content}" if cand.kb_content else "\nKnowledge base summary: [No external summary available]"
            block = (
                f"Candidate {idx}:\n"
                f"- Entity ID: {cand.entity_id}\n"
                f"- Description: {cand.desc if cand.desc else 'No description available'}\n"
                f"- Known aliases: {aliases_str}\n"
                f"- Corpus frequency: {cand.freq}"
                f"{kb_str}"
            )
            candidate_blocks.append(block)

        all_candidates_str = "\n\n".join(candidate_blocks)

        sys_inst = system_instruction or self.system_instruction
        usr_template = user_content_template or self.user_content_template

        # format mention text with optional detected entity type.
        mention_label = f"{mention} (type: {mention_type})" if mention_type else mention

        # safely format template placeholders without failing on user text containing braces.
        user_content = usr_template.replace("{context}", context_sentence)
        user_content = user_content.replace("{mention}", mention_label)
        user_content = user_content.replace("{candidates}", all_candidates_str)
        user_content = user_content.replace("{type}", mention_type or "")

        # Apply model chat template through PromptDispatcher.
        messages = [
            {"role": "system", "content": sys_inst},
            {"role": "user", "content": user_content},
        ]
        prompt, used_ct = self.prompt_dispatcher.render_chat_prompt(
            messages=messages,
            enable_thinking=self.enable_thinking,
        )
        self._last_prompt_used_chat_template = used_ct
        return prompt

    def detect_entities(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
    ) -> List[Dict[str, str]]:
        """Extract all entity mentions matching requested types using the language model."""
        allowed_types = [t.upper() for t in entity_types] if entity_types else ["PER", "LOC", "GRP"]

        type_descriptions = {
            "PER": "People and individuals (e.g. historical figures, authors, rulers, philosophers)",
            "LOC": "Places and locations (e.g. cities, regions, countries, archaeological sites, rivers, mountains)",
            "GRP": "Groups and organizations (e.g. tribes, factions, dynasties, religious or political entities, institutions)",
        }
        types_info = "\n".join([f"- {t}: {type_descriptions.get(t, t)}" for t in allowed_types])

        sys_prompt = (
            "You are an expert named entity recognition system. Your task is to identify named entities occurring in the provided text "
            "that belong strictly to the specified entity categories."
        )

        user_prompt = (
            f"Extract all named entities from the text below that match these categories:\n"
            f"{types_info}\n\n"
            f"Text:\n\"\"\"{text}\"\"\"\n\n"
            "Instructions:\n"
            "1. Start with identifying the language that's used in this text and determine the context of the content. It could be that you are presented with a multilingual text; analyze it carefully.\n"
            "2. Using your knowledge of the language and context determine which words or phrases are proper nouns or named entities. Keep in mind that some languages have inflected forms of names/entity mentions.\n"
            "3. Extract the entity names appearing in the text for the allowed types. Each mention must be copied exactly verbatim from the text.\n"
            "4. Assign each mention its corresponding type from the allowed categories.\n"
            "5. Return the results as a strict JSON list of objects in the format:\n"
            '[{"mention": "Exact Name", "type": "PER"}]\n'
            "6. If no entities match the specified types, return an empty JSON array: [].\n"
            "7. Output only the JSON array, with no markdown code fences or explanatory text."
        )

        if getattr(self, "debugger", None):
            self.debugger.log_ner(f"Executing LLM entity detection for categories: {allowed_types}...")

        if self.backend == "gemini":
            raw_response, _ = gemini_client.generate_gemini_content(
                api_key=self.gemini_api_key,
                model=self.gemini_model,
                user_prompt=user_prompt,
                system_instruction=sys_prompt,
                temperature=0.1,
                max_output_tokens=1024,
                tracker=self.usage_tracker,
            )
            if self.usage_callback and self.usage_tracker:
                self.usage_callback(self.usage_tracker.get_summary())
        else:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
            prompt, used_ct = self.prompt_dispatcher.render_chat_prompt(
                messages=messages,
                enable_thinking=self.enable_thinking,
            )
            raw_response = self._generate_response(prompt, used_chat_template=used_ct)

        parsed_entities = self._parse_detected_entities(raw_response, allowed_types)
        if getattr(self, "debugger", None):
            self.debugger.log_ner(f"LLM extraction identified {len(parsed_entities)} entities.", details=parsed_entities)
        return parsed_entities

    @staticmethod
    def _parse_detected_entities(raw_response: str, allowed_types: List[str]) -> List[Dict[str, str]]:
        """Parse entity mentions and categories from raw model output."""
        cleaned = raw_response.strip()
        # strip markdown code blocks if present.
        match_fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, re.DOTALL)
        if match_fence:
            cleaned = match_fence.group(1).strip()
        else:
            match_arr = re.search(r"\[\s*\{.*?\}\s*\]", cleaned, re.DOTALL)
            if match_arr:
                cleaned = match_arr.group(0).strip()

        parsed_items: List[Dict[str, str]] = []
        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        m = str(item.get("mention", "")).strip()
                        t = str(item.get("type", "")).strip().upper()
                        if m and t in allowed_types:
                            parsed_items.append({"mention": m, "type": t})
                return parsed_items
        except Exception as err:
            logger.warning(f"Direct JSON parsing of detected entities failed: {err}. Attempting regex fallback.")

        # regex fallback for JSON-like structures.
        pattern = re.compile(
            r'\{\s*"mention"\s*:\s*"([^"]+)"\s*,\s*"type"\s*:\s*"([^"]+)"\s*\}',
            re.DOTALL,
        )
        for match in pattern.finditer(raw_response):
            m = match.group(1).strip()
            t = match.group(2).strip().upper()
            if m and t in allowed_types:
                parsed_items.append({"mention": m, "type": t})

        return parsed_items

    def detect_entity_spans(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Detect entity mentions and locate their start and end character offsets in text."""
        detected = self.detect_entities(text, entity_types=entity_types)
        if not detected:
            return []

        # deduplicate mentions while preserving type.
        unique_mentions: Dict[str, str] = {}
        for item in detected:
            m = item["mention"]
            t = item["type"]
            if m not in unique_mentions:
                unique_mentions[m] = t

        # sort mentions by length descending to match longer multi-word names first.
        sorted_mentions = sorted(unique_mentions.keys(), key=len, reverse=True)

        spans: List[Dict[str, Any]] = []
        claimed_intervals: List[Tuple[int, int]] = []

        for mention in sorted_mentions:
            m_type = unique_mentions[mention]
            escaped_m = re.escape(mention)
            prefix_bound = r"\b" if mention[0].isalnum() else ""
            suffix_bound = r"\b" if mention[-1].isalnum() else ""
            regex_pattern = re.compile(f"{prefix_bound}{escaped_m}{suffix_bound}")

            for match in regex_pattern.finditer(text):
                s, e = match.span()
                overlaps = any(s < existing_e and e > existing_s for existing_s, existing_e in claimed_intervals)
                if not overlaps:
                    claimed_intervals.append((s, e))
                    spans.append({
                        "mention": text[s:e],
                        "type": m_type,
                        "start_char": s,
                        "end_char": e,
                    })

        # sort detected spans in document order (by start_char).
        spans.sort(key=lambda item: item["start_char"])
        return spans

    def _generate_response(
        self,
        prompt: str,
        worker_idx: int = 0,
        used_chat_template: Optional[bool] = None,
    ) -> str:
        """Generate response text from the language model given an input prompt via PromptDispatcher."""
        if self.models_pool and worker_idx < len(self.models_pool):
            target_device, tokenizer, model = self.models_pool[worker_idx]
        else:
            target_device = self.model.device if hasattr(self.model, "device") else (torch.device("cuda") if self.device == "cuda" else torch.device("cpu"))
            tokenizer = self.tokenizer
            model = self.model

        dispatcher = self.prompt_dispatcher
        if tokenizer is not dispatcher.tokenizer:
            dispatcher = PromptDispatcher(
                model_name_or_path=self.model_name_or_path,
                config=dispatcher.config,
                tokenizer=tokenizer,
                backend="huggingface",
            )

        ct_flag = self._last_prompt_used_chat_template if used_chat_template is None else bool(used_chat_template)
        inputs = dispatcher.tokenize_prompt(prompt, device=target_device, used_chat_template=ct_flag)
        gen_kwargs = dispatcher.get_generation_kwargs(
            model=model,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        with torch.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)

        # Decode newly generated tokens and strip thinking/control wrappers cleanly.
        generated_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        parsed = dispatcher.decode_and_parse(generated_tokens)
        return parsed.visible_text.strip()

    def _generate_llm_text(self, user_prompt: str, system_prompt: Optional[str] = None) -> str:
        """Execute text generation against Gemini or local Hugging Face model for NER fallback."""
        sys_inst = system_prompt or self.system_instruction
        if self.backend == "gemini":
            resp, _ = gemini_client.generate_gemini_content(
                api_key=self.gemini_api_key,
                model=self.gemini_model,
                user_prompt=user_prompt,
                system_instruction=sys_inst,
                temperature=self.temperature,
                max_output_tokens=min(4096, max(512, self.max_new_tokens)),
                tracker=self.usage_tracker,
            )
            if self.usage_callback and self.usage_tracker:
                self.usage_callback(self.usage_tracker.get_summary())
            return resp
        messages = [
            {"role": "system", "content": sys_inst},
            {"role": "user", "content": user_prompt},
        ]
        prompt, used_ct = self.prompt_dispatcher.render_chat_prompt(
            messages=messages,
            enable_thinking=self.enable_thinking,
        )
        return self._generate_response(prompt, used_chat_template=used_ct)

    @staticmethod
    def _parse_entity_id(response_text: str, fallback_candidates: List[CandidateEntity]) -> Tuple[str, str]:
        """Extract the selected entity ID and reasoning from the model output."""
        cleaned_text, _ = strip_thinking_and_extract(response_text)
        text_to_parse = cleaned_text or response_text
        match = re.search(r"<SELECTED_ID>\s*(Q\d+|NIL)\s*</SELECTED_ID>", text_to_parse, re.IGNORECASE)
        if match:
            selected_id = match.group(1).upper()
            return selected_id, text_to_parse

        # secondary regex check for Q-id patterns in output.
        q_matches = re.findall(r"\bQ\d+\b", text_to_parse)
        if q_matches:
            if fallback_candidates:
                valid_ids = {cand.entity_id for cand in fallback_candidates}
                for q_id in q_matches:
                    if q_id in valid_ids:
                        return q_id, text_to_parse
            else:
                return q_matches[0], text_to_parse

        # fallback to the top ranked candidate if parsing fails.
        if fallback_candidates:
            return fallback_candidates[0].entity_id, text_to_parse

        return "NIL", text_to_parse

    def _run_zero_match_fallback(
        self,
        sentence: str,
        mention: str,
        mention_type: Optional[str] = None,
        worker_idx: int = 0,
    ) -> Tuple[str, str]:
        """Invoke language model reasoning to identify the Wikidata entity ID when no surface candidate exists in the index."""
        system_prompt = (
            "You are an expert entity linking system for historical texts. "
            "The target mention has no direct surface match in the local database. "
            "Using the sentence context and historical knowledge, identify the standard Wikidata entity ID (Q-ID) for this entity. "
            "If the entity is unknown, fictitious, or cannot be identified with high confidence, return NIL.\n\n"
            "Format your response as:\n"
            "Reasoning: <brief explanation>\n"
            "<SELECTED_ID>QXXXXXX or NIL</SELECTED_ID>"
        )
        user_prompt = (
            f"Sentence: \"{sentence}\"\n"
            f"Mention to link: \"{mention}\"" + (f" (type: {mention_type})" if mention_type else "") + "\n\n"
            "Identify the Wikidata entity ID or NIL:"
        )
        if self.backend == "gemini":
            try:
                resp = gemini_client.generate_gemini_content(
                    prompt=user_prompt,
                    api_key=self.gemini_api_key,
                    model=self.gemini_model,
                    system_instruction=system_prompt,
                    temperature=self.temperature,
                    max_output_tokens=self.max_new_tokens,
                    usage_tracker=self.usage_tracker,
                    usage_callback=self.usage_callback,
                )
                return self._parse_entity_id(resp, fallback_candidates=[])
            except Exception as e:
                logger.warning(f"Gemini zero-match fallback failed: {e}")
                return "NIL", f"Zero-match fallback failed: {e}"
        else:
            if not TRANSFORMERS_AVAILABLE or self.tokenizer is None:
                return "NIL", "Zero-match fallback unavailable: local model not loaded."
            try:
                if self.models_pool and worker_idx < len(self.models_pool):
                    _, tokenizer, _ = self.models_pool[worker_idx]
                else:
                    tokenizer = self.tokenizer
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                prompt_text, used_ct = self.prompt_dispatcher.render_chat_prompt(
                    messages=messages,
                    enable_thinking=self.enable_thinking,
                )
                resp = self._generate_response(prompt_text, worker_idx=worker_idx, used_chat_template=used_ct)
                return self._parse_entity_id(resp, fallback_candidates=[])
            except Exception as e:
                logger.warning(f"Local model zero-match fallback failed: {e}")
                return "NIL", f"Zero-match fallback failed: {e}"

    def link_mention(
        self,
        sentence: str,
        mention: str,
        mention_type: Optional[str] = None,
        system_instruction: Optional[str] = None,
        user_content_template: Optional[str] = None,
        worker_idx: int = 0,
    ) -> Dict[str, Any]:
        """Link a single mention to its best fitting entity ID."""
        # 1. find candidates from entities.json index.
        if getattr(self, "debugger", None):
            self.debugger.log_mcp("OUTGOING_REQUEST", "find_candidates", {"mention": mention, "type": mention_type, "top_k": self.max_candidates}, None, from_cache=False)

        candidates = self.index.find_candidates(mention, mention_type=mention_type, top_k=self.max_candidates)

        if getattr(self, "debugger", None):
            self.debugger.log_mcp("INCOMING_RESPONSE", "find_candidates", {"mention": mention}, [c.entity_id for c in candidates], from_cache=False)

        if not candidates:
            if getattr(self, "debugger", None):
                self.debugger.log_clustering(f"Zero candidates found in index for mention '{mention}'; invoking parametric LLM fallback...")

            # zero-match fallback using parametric LLM knowledge when enabled.
            if self.enable_llm_zero_match_fallback:
                selected_id, reasoning = self._run_zero_match_fallback(
                    sentence=sentence,
                    mention=mention,
                    mention_type=mention_type,
                    worker_idx=worker_idx,
                )
                if getattr(self, "debugger", None):
                    model_tag = self.gemini_model if self.backend == "gemini" else self.model_name_or_path
                    self.debugger.log_llm(model_tag, f"Zero-match fallback assigned '{selected_id}' to mention '{mention}'.", details=reasoning)

                cand_details = []
                if selected_id != "NIL" and selected_id in self.index.entity_map:
                    item = self.index.entity_map[selected_id]
                    kb_content = self.kb_loader.load_entity_summary(selected_id)
                    cand_details.append({
                        "entity_id": selected_id,
                        "desc": item.get("desc", ""),
                        "aliases": item.get("aliases", []),
                        "freq": item.get("freq", 0),
                        "match_score": 1.0,
                        "has_summary": bool(kb_content),
                        "summary_snippet": (kb_content[:200] + "...") if len(kb_content) > 200 else kb_content,
                    })
                return {
                    "mention": mention,
                    "type": mention_type,
                    "entity_id": selected_id,
                    "reasoning": reasoning,
                    "candidates_considered": [selected_id] if selected_id != "NIL" else [],
                    "candidate_details": cand_details,
                }

            if getattr(self, "debugger", None):
                self.debugger.log_clustering(f"Parametric fallback disabled; mention '{mention}' marked NIL.")

            return {
                "mention": mention,
                "type": mention_type,
                "entity_id": "NIL",
                "reasoning": "No candidate entities found in entities.json.",
                "candidates_considered": [],
                "candidate_details": [],
            }

        # 2. load canonical summary.txt file content for each candidate.
        candidate_details = []
        for cand in candidates:
            cand.kb_content = self.kb_loader.load_entity_summary(cand.entity_id)
            candidate_details.append({
                "entity_id": cand.entity_id,
                "desc": cand.desc,
                "aliases": cand.aliases,
                "freq": cand.freq,
                "match_score": cand.match_score,
                "has_summary": bool(cand.kb_content),
                "summary_snippet": (cand.kb_content[:200] + "...") if len(cand.kb_content) > 200 else cand.kb_content,
            })

        if getattr(self, "debugger", None):
            loaded_summaries = [c.entity_id for c in candidates if c.kb_content]
            if loaded_summaries:
                self.debugger.log_mcp("CACHE_HIT", "load_summaries", {"mention": mention}, {"loaded_summaries": loaded_summaries}, from_cache=True)

        # 3. build prompt and query the language model.
        model_tag = self.gemini_model if self.backend == "gemini" else self.model_name_or_path
        if getattr(self, "debugger", None):
            self.debugger.log_llm(model_tag, f"Prompting model to disambiguate mention '{mention}' across {len(candidates)} candidates...")

        if self.backend == "gemini":
            candidate_blocks = []
            for idx, cand in enumerate(candidates, start=1):
                aliases_str = ", ".join(cand.aliases[:8]) if cand.aliases else "None"
                kb_str = f"\nKnowledge base summary:\n{cand.kb_content}" if cand.kb_content else "\nKnowledge base summary: [No external summary available]"
                block = (
                    f"Candidate {idx}:\n"
                    f"- Entity ID: {cand.entity_id}\n"
                    f"- Description: {cand.desc if cand.desc else 'No description available'}\n"
                    f"- Known aliases: {aliases_str}\n"
                    f"- Corpus frequency: {cand.freq}"
                    f"{kb_str}"
                )
                candidate_blocks.append(block)

            all_candidates_str = "\n\n".join(candidate_blocks)
            mention_label = f"{mention} (type: {mention_type})" if mention_type else mention
            usr_template = user_content_template or self.user_content_template
            user_content = usr_template.replace("{context}", sentence)
            user_content = user_content.replace("{mention}", mention_label)
            user_content = user_content.replace("{candidates}", all_candidates_str)
            user_content = user_content.replace("{type}", mention_type or "")
            sys_inst = system_instruction or self.system_instruction

            raw_response, _ = gemini_client.generate_gemini_content(
                api_key=self.gemini_api_key,
                model=self.gemini_model,
                user_prompt=user_content,
                system_instruction=sys_inst,
                temperature=self.temperature,
                max_output_tokens=self.max_new_tokens,
                tracker=self.usage_tracker,
            )
            if self.usage_callback and self.usage_tracker:
                self.usage_callback(self.usage_tracker.get_summary())
        else:
            prompt = self._build_prompt(
                context_sentence=sentence,
                mention=mention,
                candidates=candidates,
                system_instruction=system_instruction,
                user_content_template=user_content_template,
                mention_type=mention_type,
            )
            raw_response = self._generate_response(prompt, worker_idx=worker_idx)

        # 4. parse chosen entity ID.
        selected_id, reasoning = self._parse_entity_id(raw_response, candidates)
        if getattr(self, "debugger", None):
            self.debugger.log_llm(model_tag, f"Disambiguation result for '{mention}': {selected_id}", details=reasoning)

        return {
            "mention": mention,
            "type": mention_type,
            "entity_id": selected_id,
            "reasoning": reasoning,
            "candidates_considered": [c.entity_id for c in candidates],
            "candidate_details": candidate_details,
        }

    def link_entities(
        self,
        query: str,
        output_format: str = "list",
        show_progress: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        self_detect: bool = False,
        entity_types: Optional[List[str]] = None,
        precomputed_spans: Optional[List[Dict[str, Any]]] = None,
        detected_language: Optional[str] = None,
        system_instruction: Optional[str] = None,
        user_content_template: Optional[str] = None,
    ) -> Union[List[str], str, List[Dict[str, Any]], Dict[str, Any]]:
        """Process a query or large text and link all entities.

        Parameters:
            query: Input string (with <START>...<END> tags, or plain text if self_detect=True).
            output_format: Desired output format:
                - 'list': Returns a list of entity IDs in order of occurrence, e.g. ['Q123', 'Q456'].
                - 'embedded': Returns text with entity IDs embedded, e.g. '<START KB_ID=Q123>Homer<END> wrote in Greek.'
                - 'detailed': Returns a list of dictionaries with mention, entity ID, reasoning, and candidates.
                - 'json': Returns a structured dictionary containing all metadata and mentions.
            show_progress: Whether to display a tqdm progress bar across mentions for large texts.
            progress_callback: Optional callback function with signature (current_index, total_count, current_mention).
            self_detect: Whether to automatically detect entity mentions without requiring tags.
            entity_types: Subset of entity categories to look for when self_detect is True (PER, LOC, GRP).
            precomputed_spans: Optional pre-extracted mention spans from batch NER.
            detected_language: Optional pre-detected ISO language code from batch NER.
            system_instruction: Optional custom system prompt overriding default.
            user_content_template: Optional custom user prompt template overriding default.
        """
        doc_lang = detected_language
        orig_doc_lang = getattr(self, "doc_language", "auto")
        self.last_detected_language = detected_language
        self.last_detector_backend = ""
        self.last_ner_fallback_notice = None
        self.last_recommended_spacy_models = []

        if getattr(self, "debugger", None):
            self.debugger.log_settings(f"Starting entity linking pipeline on input document ({len(query)} characters)...")

        effective_forced_lang = (
            self.ner_language
            if getattr(self, "ner_language", "auto") != "auto"
            else (orig_doc_lang if orig_doc_lang not in ("auto", "en", "") else None)
        )

        if precomputed_spans is not None:
            detected_spans = precomputed_spans
            if getattr(self, "debugger", None):
                self.debugger.log_ner(f"Loaded {len(detected_spans)} precomputed spans.")
            matches_info = [
                {
                    "mention": span["mention"],
                    "start_char": span["start_char"],
                    "end_char": span["end_char"],
                    "type": span.get("type"),
                }
                for span in detected_spans
            ]
        elif self_detect:
            if getattr(self, "ner_pipeline", None) is not None:
                if getattr(self, "debugger", None):
                    self.debugger.log_ner(
                        f"Executing NER extraction (engine: '{self.ner_engine}', language: '{self.ner_language}', threshold: {self.ner_threshold})..."
                    )
                doc_res = self.ner_pipeline.extract_document(
                    text=query,
                    entity_types=entity_types,
                    forced_language=effective_forced_lang,
                    engine_override=self.ner_engine,
                )
                detected_spans = [s.to_dict() for s in doc_res.spans]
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
                    self.debugger.log_ner(f"Self-detection found {len(detected_spans)} mention spans.", details=detected_spans)
            else:
                if getattr(self, "debugger", None):
                    self.debugger.log_ner(f"Executing LLM self-detection (categories: {entity_types or ['PER', 'LOC', 'GRP']})...")
                detected_spans = self.detect_entity_spans(query, entity_types=entity_types)
                if getattr(self, "debugger", None):
                    self.debugger.log_ner(f"Self-detection found {len(detected_spans)} mention spans.", details=detected_spans)

            matches_info = [
                {
                    "mention": span["mention"],
                    "start_char": span["start_char"],
                    "end_char": span["end_char"],
                    "type": span.get("type"),
                }
                for span in detected_spans
            ]
        else:
            # find all <START>...<END> occurrences.
            pattern = re.compile(r"<START>(.*?)<END>", re.DOTALL)
            matches = list(pattern.finditer(query))
            if getattr(self, "debugger", None):
                self.debugger.log_ner(f"Found {len(matches)} tagged mention spans in input document.")

            matches_info = [
                {
                    "mention": match.group(1).strip(),
                    "start_char": match.span()[0],
                    "end_char": match.span()[1],
                    "type": None,
                }
                for match in matches
            ]

        # detect language when not yet determined (for example self_detect=False or LLM-only self-detection).
        if not doc_lang and (orig_doc_lang in ("auto", "") or effective_forced_lang is None) and LanguageDetector is not None:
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
                    self.debugger.log_lang_detect(f"Language detection unavailable ({det_err}); using 'en'.")

        if doc_lang and (orig_doc_lang in ("auto", "en", "") or getattr(self, "ner_language", "auto") != "auto"):
            self.doc_language = doc_lang

        try:
            if not matches_info:
                warn_msg = (
                    "No entity mentions detected in input text during self-detection."
                    if self_detect
                    else "No <START>...<END> tokens found in input query."
                )
                logger.warning(warn_msg)
                if getattr(self, "debugger", None):
                    self.debugger.log_error(warn_msg)
                if progress_callback:
                    progress_callback(0, 0, "")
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
                        "detected_language": self.last_detected_language or (self.doc_language if self.doc_language not in ("auto", "") else "en"),
                        "detector_backend": self.last_detector_backend,
                        "ner_fallback_notice": self.last_ner_fallback_notice,
                        "recommended_spacy_models": self.last_recommended_spacy_models,
                    }
                elif output_format == "reasoned_txt":
                    return self.format_reasoned_text("", query, [])
                else:
                    return []

            linked_results: List[Dict[str, Any]] = []
            entity_id_list: List[str] = []
            total_mentions = len(matches_info)

            # report initial progress before beginning entity disambiguation loop.
            if progress_callback and total_mentions > 0:
                progress_callback(0, total_mentions, "")

            # process mentions in parallel across GPUs if multiple local models are available.
            if self.backend == "local" and len(self.models_pool) >= 2 and total_mentions > 1:
                num_workers = len(self.models_pool)
                completed_lock = threading.Lock()
                completed_count = 0
                results_by_idx: List[Optional[Dict[str, Any]]] = [None] * total_mentions

                def resolve_mention_task(orig_idx: int, item_data: Dict[str, Any], pool_worker_id: int) -> Tuple[int, Dict[str, Any]]:
                    nonlocal completed_count
                    m_text = item_data["mention"]
                    s_pos = item_data["start_char"]
                    e_pos = item_data["end_char"]
                    m_type = item_data.get("type")

                    ctx_snippet = self._extract_context_window(
                        full_text=query,
                        start_char=s_pos,
                        end_char=e_pos,
                        window_chars=self.context_window_chars,
                    )

                    info = self.link_mention(
                        sentence=ctx_snippet,
                        mention=m_text,
                        mention_type=m_type,
                        system_instruction=system_instruction,
                        user_content_template=user_content_template,
                        worker_idx=pool_worker_id,
                    )
                    info["start_char"] = s_pos
                    info["end_char"] = e_pos

                    with completed_lock:
                        completed_count += 1
                        cur_cnt = completed_count
                        if progress_callback:
                            progress_callback(cur_cnt, total_mentions, m_text)

                    return (orig_idx, info)

                with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
                    futures = [
                        executor.submit(resolve_mention_task, i, item, i % num_workers)
                        for i, item in enumerate(matches_info)
                    ]
                    for future in concurrent.futures.as_completed(futures):
                        i, info = future.result()
                        results_by_idx[i] = info

                linked_results = [r for r in results_by_idx if r is not None]
                entity_id_list = [r["entity_id"] for r in linked_results]

            else:
                # iterator with optional tqdm progress bar for large and long texts.
                match_iter = matches_info
                if show_progress and TQDM_AVAILABLE:
                    match_iter = tqdm(matches_info, desc="Linking entities", unit="mention", dynamic_ncols=True)

                # process each mention in order of occurrence with extracted contextual window.
                for idx, item in enumerate(match_iter):
                    mention_text = item["mention"]
                    start_pos = item["start_char"]
                    end_pos = item["end_char"]
                    mention_type = item.get("type")

                    # extract local context window around this mention for long texts.
                    context_snippet = self._extract_context_window(
                        full_text=query,
                        start_char=start_pos,
                        end_char=end_pos,
                        window_chars=self.context_window_chars,
                    )

                    # execute disambiguation inference.
                    link_info = self.link_mention(
                        sentence=context_snippet,
                        mention=mention_text,
                        mention_type=mention_type,
                        system_instruction=system_instruction,
                        user_content_template=user_content_template,
                        worker_idx=0,
                    )
                    link_info["start_char"] = start_pos
                    link_info["end_char"] = end_pos
                    linked_results.append(link_info)
                    entity_id_list.append(link_info["entity_id"])

                    if progress_callback:
                        progress_callback(idx + 1, total_mentions, mention_text)

            if getattr(self, "debugger", None):
                self.debugger.log_result(
                    f"Completed entity linking for {total_mentions} mention(s). Selected entity IDs: {entity_id_list}",
                    details={"entity_ids": entity_id_list, "total_entities": len(entity_id_list)},
                )

            # return formatted result based on requested output_format.
            if output_format == "list":
                return entity_id_list

            elif output_format == "embedded":
                # reconstruct text by replacing each mention or tag with <START KB_ID=entity_id>mention<END>.
                embedded_text = query
                for item, info in zip(reversed(matches_info), reversed(linked_results)):
                    s_pos = item["start_char"]
                    e_pos = item["end_char"]
                    mention_text = item["mention"]
                    replacement = f"<START KB_ID={info['entity_id']}>{mention_text}<END>"
                    embedded_text = embedded_text[:s_pos] + replacement + embedded_text[e_pos:]
                return embedded_text

            elif output_format == "detailed":
                return linked_results

            elif output_format == "json":
                embedded_text = query
                for item, info in zip(reversed(matches_info), reversed(linked_results)):
                    s_pos = item["start_char"]
                    e_pos = item["end_char"]
                    mention_text = item["mention"]
                    replacement = f"<START KB_ID={info['entity_id']}>{mention_text}<END>"
                    embedded_text = embedded_text[:s_pos] + replacement + embedded_text[e_pos:]
                return {
                    "original_text": query,
                    "embedded_text": embedded_text,
                    "entity_ids": entity_id_list,
                    "total_entities": len(entity_id_list),
                    "detected_language": self.last_detected_language or (self.doc_language if self.doc_language not in ("auto", "") else "en"),
                    "detector_backend": self.last_detector_backend,
                    "ner_fallback_notice": self.last_ner_fallback_notice,
                    "recommended_spacy_models": self.last_recommended_spacy_models,
                    "entities": linked_results,
                }

            elif output_format == "reasoned_txt":
                embedded_text = query
                for item, info in zip(reversed(matches_info), reversed(linked_results)):
                    s_pos = item["start_char"]
                    e_pos = item["end_char"]
                    mention_text = item["mention"]
                    replacement = f"<START KB_ID={info['entity_id']}>{mention_text}<END>"
                    embedded_text = embedded_text[:s_pos] + replacement + embedded_text[e_pos:]
                return self.format_reasoned_text(
                    source_name="",
                    embedded_text=embedded_text,
                    entities=linked_results,
                )

            else:
                raise ValueError(f"Unknown output_format '{output_format}'. Use 'json', 'reasoned_txt', 'embedded', 'detailed', or 'list'.")
        finally:
            self.doc_language = orig_doc_lang

    def link_file(
        self,
        input_file_path: Union[str, Path],
        output_file_path: Optional[Union[str, Path]] = None,
        output_format: str = "embedded",
        show_progress: bool = True,
        self_detect: bool = False,
        entity_types: Optional[List[str]] = None,
        system_instruction: Optional[str] = None,
        user_content_template: Optional[str] = None,
    ) -> Union[List[str], str, List[Dict[str, Any]], Dict[str, Any]]:
        """Perform entity linking on a text file for large and long texts."""
        in_path = Path(input_file_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input file not found at: {in_path}")

        logger.info(f"Reading long text from file: {in_path}")
        with open(in_path, "r", encoding="utf-8", errors="ignore") as file:
            text_content = file.read()

        logger.info(f"Loaded text with {len(text_content)} characters. Starting entity linking.")
        result = self.link_entities(
            query=text_content,
            output_format=output_format,
            show_progress=show_progress,
            self_detect=self_detect,
            entity_types=entity_types,
            system_instruction=system_instruction,
            user_content_template=user_content_template,
        )

        if output_file_path:
            out_path = Path(output_file_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as out_file:
                if isinstance(result, (dict, list)):
                    json.dump(result, out_file, indent=2, ensure_ascii=False)
                else:
                    out_file.write(str(result))
            logger.info(f"Results successfully saved to {out_path}")

        return result

    @staticmethod
    def format_reasoned_text(
        source_name: str,
        embedded_text: str,
        entities: List[Dict[str, Any]],
    ) -> str:
        """Format resolved embedded text and LLM reasoning into a readable text report."""
        lines = []
        if source_name:
            lines.append(f"=== DOCUMENT: {source_name} ===")
        else:
            lines.append("=== DOCUMENT RESOLVED ENTITIES ===")
        lines.append(embedded_text)
        lines.append("")
        lines.append("=== LINKING BREAKDOWN & REASONING ===")
        lines.append(f"Total entity mentions: {len(entities)}")
        lines.append("-" * 60)

        for idx, item in enumerate(entities, start=1):
            mention = item.get("mention", "")
            sel_id = item.get("entity_id", "NIL")
            ent_type = item.get("type")
            type_str = f" [{ent_type}]" if ent_type else ""
            reasoning = item.get("reasoning", "").strip()
            candidates = item.get("candidate_details", [])

            lines.append(f"Mention #{idx}: \"{mention}\"{type_str} -> {sel_id}")
            lines.append(f"Model reasoning:\n{reasoning}")

            if candidates:
                lines.append("Candidates considered:")
                for cand in candidates:
                    c_id = cand.get("entity_id", "")
                    c_desc = cand.get("desc", "")
                    c_score = cand.get("match_score", 0.0)
                    is_sel = " (SELECTED)" if c_id == sel_id else ""
                    lines.append(f"  * {c_id}{is_sel} (score: {c_score:.2f}): {c_desc}")
            lines.append("-" * 60)

        return "\n".join(lines)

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
        system_instruction: Optional[str] = None,
        user_content_template: Optional[str] = None,
        file_progress_callback: Optional[Callable[[int, int, str], None]] = None,
        mention_progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Perform bulk batch entity linking or TSV preprocessing on all files in a directory."""
        in_path = Path(input_dir)
        out_path = Path(output_dir)
        if not in_path.is_dir():
            raise NotADirectoryError(f"Input directory does not exist: {in_path}")

        out_path.mkdir(parents=True, exist_ok=True)

        candidate_files = sorted(
            [f for f in in_path.iterdir() if f.is_file() and f.suffix.lower() in (".tsv", ".conllu", ".conll", ".txt")]
        )
        total_files = len(candidate_files)
        logger.info(f"Found {total_files} file(s) for bulk processing in {in_path}.")
        if getattr(self, "debugger", None):
            self.debugger.log_settings(f"Starting bulk directory processing: found {total_files} file(s) in {in_path}.")

        results_summary: Dict[str, Any] = {
            "total_files": total_files,
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "files": [],
        }

        # resolve output extension.
        if output_format == "json":
            out_ext = ".json"
        elif output_format in ("reasoned_txt", "embedded"):
            out_ext = ".txt"
        else:
            out_ext = ".json" if output_format == "detailed" else ".txt"

        if preprocess_only:
            out_ext = ".txt"

        # Phase 1: batch NER pre-pass if self-detection and batch grouping are enabled.
        batch_spans_map: Dict[str, Any] = {}
        if not preprocess_only and self_detect and getattr(self, "batch_grouping", True) and getattr(self, "ner_pipeline", None) is not None:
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
                                    if getattr(self, "ner_language", "auto") != "auto"
                                    else (self.doc_language if getattr(self, "doc_language", "auto") not in ("auto", "en", "") else None)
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

        for idx, file_item in enumerate(candidate_files, start=1):
            target_out_file = out_path / f"{file_item.stem}{out_ext}"

            # skip file if output file already exists on disk.
            if not overwrite and target_out_file.exists() and target_out_file.stat().st_size > 0:
                logger.info(f"Skipping {file_item.name}: {target_out_file.name} already exists.")
                results_summary["skipped"] += 1
                results_summary["files"].append({
                    "file_name": file_item.name,
                    "status": "skipped",
                    "output_file": str(target_out_file),
                })
                if file_progress_callback:
                    file_progress_callback(idx, total_files, file_item.name)
                continue

            if file_progress_callback:
                file_progress_callback(idx, total_files, file_item.name)

            try:
                # determine input file processing branch.
                if file_item.suffix.lower() in (".tsv", ".conllu", ".conll"):
                    # preprocess BIO TSV with error correction and type filtering.
                    from utilities import bio_preprocessor
                    text_content = bio_preprocessor.preprocess_bio_tsv_file(
                        input_file_path=file_item,
                        allowed_types=allowed_types,
                        verbose=True,
                    )

                    if preprocess_only:
                        # write preprocessed sentence-per-line tagged text directly.
                        with open(target_out_file, "w", encoding="utf-8") as out_f:
                            out_f.write(text_content)
                        logger.info(f"Preprocessed and saved: {target_out_file}")
                        results_summary["processed"] += 1
                        results_summary["files"].append({
                            "file_name": file_item.name,
                            "status": "preprocessed",
                            "output_file": str(target_out_file),
                        })
                        continue

                    # run entity linking on preprocessed tagged text.
                    link_result = self.link_entities(
                        query=text_content,
                        output_format=output_format,
                        show_progress=False,
                        progress_callback=mention_progress_callback,
                        self_detect=False,
                        system_instruction=system_instruction,
                        user_content_template=user_content_template,
                    )

                else:
                    # plain text input file.
                    if preprocess_only:
                        logger.info(f"Skipping plain text file in preprocess-only mode: {file_item.name}")
                        results_summary["skipped"] += 1
                        continue

                    with open(file_item, "r", encoding="utf-8", errors="ignore") as in_f:
                        text_content = in_f.read()

                    pre_spans = None
                    det_lang = None
                    if file_item.name in batch_spans_map:
                        doc_res = batch_spans_map[file_item.name]
                        pre_spans = [s.to_dict() for s in doc_res.spans]
                        det_lang = doc_res.detected_language

                    link_result = self.link_entities(
                        query=text_content,
                        output_format=output_format,
                        show_progress=False,
                        progress_callback=mention_progress_callback,
                        self_detect=self_detect,
                        entity_types=entity_types,
                        precomputed_spans=pre_spans,
                        detected_language=det_lang,
                        system_instruction=system_instruction,
                        user_content_template=user_content_template,
                    )

                # intermittently save completed file immediately to disk.
                if isinstance(link_result, dict) and output_format == "json":
                    link_result["source_file"] = file_item.name
                    with open(target_out_file, "w", encoding="utf-8") as out_f:
                        json.dump(link_result, out_f, indent=2, ensure_ascii=False)
                elif isinstance(link_result, (dict, list)):
                    with open(target_out_file, "w", encoding="utf-8") as out_f:
                        json.dump(link_result, out_f, indent=2, ensure_ascii=False)
                else:
                    with open(target_out_file, "w", encoding="utf-8") as out_f:
                        out_f.write(str(link_result))

                logger.info(f"Completed and saved output file: {target_out_file}")
                results_summary["processed"] += 1
                results_summary["files"].append({
                    "file_name": file_item.name,
                    "status": "completed",
                    "output_file": str(target_out_file),
                })

            except Exception as err:
                logger.error(f"Error processing {file_item.name}: {err}")
                results_summary["failed"] += 1
                results_summary["files"].append({
                    "file_name": file_item.name,
                    "status": "error",
                    "error": str(err),
                })

        if getattr(self, "debugger", None):
            self.debugger.log_result(
                f"Batch directory processing completed: {results_summary['processed']}/{total_files} processed, "
                f"{results_summary['skipped']} skipped, {results_summary['failed']} failed.",
                details=results_summary,
            )

        return results_summary


def setup_gpu_device(num_gpus: int = 1, debugger: Optional[Any] = None) -> str:
    """Configure visible CUDA devices, enforce the kernel GPU limit, and return the device string."""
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
        return "cpu"

    if torch.cuda.is_available() and torch.cuda.device_count() <= 1:
        primary_idx = 0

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
                        debugger.log(SubtaskColor.GPT_EL_SETTINGS, "SETTINGS", line)
            elif hasattr(debugger, "log_settings"):
                debugger.log_settings(f"Hardware initialization: set active PyTorch device to 'cuda:{primary_idx}' (limit: {num_gpus} GPU(s)).")
        except Exception:
            pass

    return "cuda"


def parse_cli_arguments() -> argparse.Namespace:
    """Parse command line arguments for entity linking inference on text inputs, files, or entire directories."""
    parser = argparse.ArgumentParser(
        description="Run local GPT entity linking inference on text inputs, files, or entire directories."
    )
    # input source arguments.
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--text",
        "-t",
        type=str,
        help="Input text string (contains <START>mention<END> tags, or plain text if --self_detect is set).",
    )
    input_group.add_argument(
        "--input_file",
        "-i",
        type=str,
        help="Path to a text file (contains <START>mention<END> tags, or plain text if --self_detect is set).",
    )
    input_group.add_argument(
        "--input_dir",
        "-id",
        type=str,
        help="Path to directory containing .tsv or .txt files for bulk processing.",
    )

    # output arguments.
    parser.add_argument(
        "--output_file",
        "-o",
        type=str,
        default=None,
        help="Optional path to save single file output result.",
    )
    parser.add_argument(
        "--output_dir",
        "-od",
        type=str,
        default=None,
        help="Directory where bulk processing output files will be saved.",
    )
    parser.add_argument(
        "--output_format",
        "-f",
        type=str,
        choices=["json", "reasoned_txt", "embedded", "list", "detailed"],
        default="json",
        help="Output format to produce (json [default], reasoned_txt, embedded, list, or detailed).",
    )
    parser.add_argument(
        "--bio_types",
        nargs="+",
        choices=["PER", "LOC", "GRP"],
        default=["PER", "LOC", "GRP"],
        help="Subset of entity types to extract from BIO TSV files (PER, LOC, GRP).",
    )
    parser.add_argument(
        "--preprocess_only",
        action="store_true",
        help="Preprocess TSV files to sentence-per-line tagged text without running model inference.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files instead of skipping them.",
    )

    # knowledge base and model arguments.
    parser.add_argument(
        "--entities_path",
        type=str,
        default="entities.json",
        help="Path to entities.json candidate index file.",
    )
    parser.add_argument(
        "--summaries_dir",
        type=str,
        default="summaries",
        help="Path to the base summaries directory.",
    )
    parser.add_argument(
        "--summary_model",
        type=str,
        default=None,
        help="Model directory tag inside summaries (e.g. qwen2.5-7b-instruct-default).",
    )
    parser.add_argument(
        "--model_name_or_path",
        "-m",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Hugging Face model repository name or local path.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="Google AI Studio (Gemini)",
        choices=["Google AI Studio (Gemini)", "cuda", "cpu", "google_ai_studio", "gemini"],
        help="Inference engine device: 'Google AI Studio (Gemini)', 'cuda', or 'cpu'.",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs to use in parallel when device is 'cuda'.",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="Explicit physical GPU index or comma-separated indices to use (e.g. '0' or '1,2'). Overrides automatic idle selection.",
    )
    parser.add_argument(
        "--gemini_model",
        type=str,
        default=None,
        help="Gemini model name when using Google AI Studio (e.g. gemini-2.5-flash).",
    )
    parser.add_argument(
        "--gemini_api_key",
        type=str,
        default=None,
        help="Google AI Studio API key (defaults to GEMINI_API_KEY from .env).",
    )
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="Enable 4-bit NF4 quantization to minimize GPU VRAM.",
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Enable 8-bit quantization.",
    )
    parser.add_argument(
        "--max_candidates",
        type=int,
        default=5,
        help="Maximum candidate entities to retrieve per mention (default: 5, up to 30).",
    )
    parser.add_argument(
        "--context_window_chars",
        type=int,
        default=1200,
        help="Number of contextual characters surrounding each mention for long texts.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Generation temperature.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum tokens generated per mention reasoning prompt.",
    )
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
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress bar.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        default=False,
        help="Set to true to be able to load custom models that have not been merged into the transformers package. This could allow arbitrary code execution, so only do so for models of trusted provenance.",
    )

    # self-detection and prompt customization arguments.
    parser.add_argument(
        "--self_detect",
        action="store_true",
        help="Enable model self-detection of entity mentions instead of relying on <START>...<END> tags.",
    )
    parser.add_argument(
        "--entity_types",
        nargs="+",
        choices=["PER", "LOC", "GRP"],
        default=["PER", "LOC", "GRP"],
        help="Entity types to self-detect: PER (People), LOC (Places), GRP (Groups).",
    )
    parser.add_argument(
        "--system_instruction",
        type=str,
        default=None,
        help="Custom system instruction prompt overriding default.",
    )
    parser.add_argument(
        "--user_content_template",
        type=str,
        default=None,
        help="Custom user prompt template string with placeholders {context}, {mention}, {candidates}.",
    )
    parser.add_argument(
        "--disable_zero_match_fallback",
        action="store_true",
        help="Disable LLM parametric reasoning fallback when zero candidates are found in the index.",
    )
    # NER and language configuration arguments.
    parser.add_argument("--doc_language", type=str, default="auto", help="Target document language code or 'auto'.")
    parser.add_argument("--ner_engine", type=str, default="Auto (language-routed)", help="NER backend engine.")
    parser.add_argument("--ner_language", type=str, default="auto", help="Document language for NER: 'auto' or ISO code.")
    parser.add_argument("--ner_threshold", type=float, default=0.45, help="Confidence threshold for probabilistic NER backends.")
    parser.add_argument("--ner_config", type=str, default=None, help="Path to custom JSON NER configuration file.")
    parser.add_argument("--no_ner_batch_grouping", dest="batch_grouping", action="store_false", default=True, help="Disable language-grouped batch NER.")
    parser.add_argument("--ner_offline", action="store_true", default=False, help="Enforce strictly offline local files only loading for NER.")
    # live debugger arguments.
    parser.add_argument(
        "--debug_ui",
        action="store_true",
        help="Enable live debugger terminal output in console.",
    )
    parser.add_argument(
        "--debug_to_log",
        action="store_true",
        help="Write real-time execution steps and configuration banner to a timestamped log file.",
    )
    return parser.parse_args()


def cli_main() -> None:
    """CLI execution entrypoint for large and long text inference."""
    args = parse_cli_arguments()

    debugger = None
    if (getattr(args, "debug_ui", False) or getattr(args, "debug_to_log", False)) and DEBUGGER_AVAILABLE:
        debugger = EntityLinkerDebugger(
            version_tag="local_kb",
            debug_ui=args.debug_ui,
            debug_to_log=args.debug_to_log,
            console_echo=args.debug_ui,
        )
        debugger.start_session(
            config=vars(args),
            session_name="cli_entity_linking",
        )

    # resolve target device.
    device = args.device
    if getattr(args, "gpu", None) is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu).strip()
    if str(device).lower() == "cuda":
        setup_gpu_device(num_gpus=args.num_gpus, debugger=debugger)

    logger.info(f"Initializing GPTEntityLinker on device: {device}")
    linker = GPTEntityLinker(
        entities_path=args.entities_path,
        summaries_base_path=args.summaries_dir,
        summary_model_name=args.summary_model,
        model_name_or_path=args.model_name_or_path,
        device=device,
        num_gpus=args.num_gpus,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        trust_remote_code=args.trust_remote_code,
        max_candidates=args.max_candidates,
        context_window_chars=args.context_window_chars,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=args.enable_thinking,
        prompt_config_path=args.prompt_config,
        system_instruction=args.system_instruction,
        user_content_template=args.user_content_template,
        gemini_api_key=args.gemini_api_key,
        gemini_model=args.gemini_model,
        enable_llm_zero_match_fallback=not args.disable_zero_match_fallback,
        doc_language=args.doc_language,
        ner_engine=args.ner_engine,
        ner_language=args.ner_language,
        ner_threshold=args.ner_threshold,
        ner_config=args.ner_config,
        ner_offline=args.ner_offline,
        batch_grouping=args.batch_grouping,
        debugger=debugger,
    )

    show_progress = not args.quiet

    try:
        # handle directory bulk processing, single file input, or inline text input.
        if args.input_dir:
            target_out_dir = args.output_dir or "output"
            summary = linker.link_directory(
                input_dir=args.input_dir,
                output_dir=target_out_dir,
                output_format=args.output_format,
                allowed_types=args.bio_types,
                self_detect=args.self_detect,
                entity_types=args.entity_types,
                overwrite=args.overwrite,
                preprocess_only=args.preprocess_only,
                system_instruction=args.system_instruction,
                user_content_template=args.user_content_template,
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
                system_instruction=args.system_instruction,
                user_content_template=args.user_content_template,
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
                system_instruction=args.system_instruction,
                user_content_template=args.user_content_template,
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
    finally:
        if debugger is not None:
            debugger.close_session()


class LocalKBEntityLinkerUI:
    """Interactive Jupyter Notebook user interface for local knowledge base entity linking."""

    def __init__(self, debug_ui: bool = False, debug_to_log: bool = False):
        """Initialize UI controls and build interactive widget layout."""
        if not IPYWIDGETS_AVAILABLE:
            raise ImportError(
                "ipywidgets and IPython are required to run the interactive UI. "
                "Install them via: pip install ipywidgets"
            )
        self.linker: Optional[GPTEntityLinker] = None
        self._last_config: Dict[str, Any] = {}
        self.debug_ui = debug_ui
        self.debug_to_log = debug_to_log
        if DEBUGGER_AVAILABLE:
            self.debugger = EntityLinkerDebugger(
                version_tag="local_kb",
                debug_ui=debug_ui,
                debug_to_log=debug_to_log,
            )
        else:
            self.debugger = None
        self._build_widgets()

    def _build_widgets(self):
        """Construct all UI components and wire event callbacks."""
        label_style = {"description_width": "150px"}

        # 1. model and backend selection widgets.
        self.dd_device = widgets.Dropdown(
            options=["Google AI Studio (Gemini)", "cuda", "cpu"],
            value="Google AI Studio (Gemini)",
            description="Device / backend:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.txt_gemini_model = widgets.Text(
            value="gemini-2.5-flash",
            description="Gemini model:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.txt_gemini_api_key = widgets.Password(
            value="",
            description="API key:",
            placeholder="Enter Google AI Studio API key (or set in .env)",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.txt_hf_model = widgets.Text(
            value="Qwen/Qwen2.5-7B-Instruct",
            description="Local model:",
            style=label_style,
            layout=widgets.Layout(width="420px", display="none"),
        )
        self.chk_4bit = widgets.Checkbox(
            value=False,
            description="4-bit quantization",
            indent=False,
            layout=widgets.Layout(width="180px", display="none"),
        )
        self.chk_8bit = widgets.Checkbox(
            value=False,
            description="8-bit quantization",
            indent=False,
            layout=widgets.Layout(width="180px", display="none"),
        )
        self.chk_enable_thinking = widgets.Checkbox(
            value=False,
            description="Enable thinking",
            indent=False,
            disabled=True,
            tooltip="Enabling thinking causes a slowdown in throughput",
            layout=widgets.Layout(width="180px", display="none"),
        )

        avail_gpus = gpu_manager.get_available_gpu_count() if GPU_MANAGER_AVAILABLE else 0
        gpu_options = list(range(1, max(1, avail_gpus) + 1))
        self.dd_num_gpus = widgets.Dropdown(
            options=gpu_options,
            value=1,
            description="GPU limit:",
            style=label_style,
            layout=widgets.Layout(width="420px", display="none"),
        )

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
            is_cuda = change["new"] == "cuda"
            self.txt_gemini_model.layout.display = "block" if is_gemini else "none"
            self.txt_gemini_api_key.layout.display = "block" if is_gemini else "none"
            self.txt_hf_model.layout.display = "none" if is_gemini else "block"
            self.chk_4bit.layout.display = "none" if is_gemini else "block"
            self.chk_8bit.layout.display = "none" if is_gemini else "block"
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
                    try:
                        restrict_fn(max_gpus=int(self.dd_num_gpus.value), verbosity=0)
                    except Exception:
                        pass
            elif is_cuda:
                self.dd_num_gpus.layout.display = "block"
            else:
                self.dd_num_gpus.layout.display = "none"

        self.dd_device.observe(on_device_change, names="value")
        self.txt_hf_model.observe(_sync_thinking_widget, names="value")
        self._sync_thinking_widget = _sync_thinking_widget
        _sync_thinking_widget()

        def on_gpu_limit_change(change):
            if GPU_MANAGER_AVAILABLE:
                try:
                    restrict_fn = getattr(gpu_manager, "restrict_gpus", None) or getattr(gpu_manager, "enforce_gpu_limit", None)
                    if restrict_fn:
                        restrict_fn(max_gpus=int(change["new"]), verbosity=0)
                except Exception:
                    pass

        self.dd_num_gpus.observe(on_gpu_limit_change, names="value")

        # 2. knowledge base and index settings widgets.
        self.txt_entities_path = widgets.Text(
            value="entities.json",
            description="Entities JSON:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.txt_summaries_dir = widgets.Text(
            value="summaries",
            description="Summaries dir:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.txt_summary_model = widgets.Text(
            value="",
            placeholder="Optional summary model subdirectory",
            description="Summary model:",
            style=label_style,
            layout=widgets.Layout(width="420px"),
        )
        self.chk_zero_match_fallback = widgets.Checkbox(
            value=True,
            description="LLM zero-match parametric fallback",
            indent=False,
            layout=widgets.Layout(width="380px"),
        )
        self.slider_max_candidates = widgets.IntSlider(
            value=5,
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
        self.slider_max_new_tokens = widgets.IntSlider(
            value=512,
            min=64,
            max=2048,
            step=64,
            description="Max new tokens:",
            style=label_style,
            layout=widgets.Layout(width="380px"),
        )
        self.slider_context_window = widgets.IntSlider(
            value=1200,
            min=200,
            max=4000,
            step=100,
            description="Context window:",
            style=label_style,
            layout=widgets.Layout(width="380px"),
        )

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
            widgets.HTML("<span style='color: #757575; font-size: 11px;'>Live terminal window shows real-time execution with color coded subtasks and dual timers ([Total:xx | Step:xx]). Run logs are saved to log-local_kb_YYYYMMDD_HHMMSS.txt when enabled.</span>"),
        ])

        self.txt_doc_language = widgets.Text(
            value="auto",
            description="Doc language (fallback):",
            tooltip="Set to 'auto' for automatic language detection, or specify an ISO code (e.g. 'de') as a manual override.",
            style=label_style,
            layout=widgets.Layout(width="320px"),
        )

        model_box = widgets.VBox([
            widgets.HBox([self.dd_device, self.dd_num_gpus]),
            widgets.HBox([self.txt_gemini_model, self.txt_gemini_api_key]),
            widgets.HBox([self.txt_hf_model, self.txt_doc_language]),
            widgets.HBox([self.chk_4bit, self.chk_8bit, self.chk_enable_thinking]),
        ])
        kb_box = widgets.VBox([
            widgets.HBox([self.txt_entities_path, self.txt_summaries_dir]),
            widgets.HBox([self.txt_summary_model, self.chk_zero_match_fallback]),
            widgets.HBox([self.slider_max_candidates, self.slider_temperature]),
            widgets.HBox([self.slider_max_new_tokens, self.slider_context_window]),
        ])
        settings_accordion = widgets.Accordion(
            children=[model_box, kb_box, debug_box],
            layout=widgets.Layout(width="100%", margin="0 0 15px 0"),
        )
        settings_accordion.set_title(0, "Model & backend configuration")
        settings_accordion.set_title(1, "Knowledge base & candidate settings")
        settings_accordion.set_title(2, "Live terminal debugger & logging")
        settings_accordion.selected_index = None

        # 4. input text and mention detection widgets.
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
            self.box_categories.layout.display = "flex" if change["new"] else "none"
            self.box_ner_controls.layout.display = "block" if change["new"] else "none"

        self.chk_self_detect.observe(on_self_detect_toggle, names="value")

        self.txt_input = widgets.Textarea(
            value="",
            placeholder="Paste text containing <START>mention<END> tags, or plain text if model self-detection is enabled...",
            description="",
            layout=widgets.Layout(width="100%", height="160px"),
        )

        self.btn_run = widgets.Button(
            description="Link entities",
            button_style="primary",
            icon="play",
            layout=widgets.Layout(width="240px", height="38px"),
        )
        self.out_status = widgets.HTML(value="", layout=widgets.Layout(margin="6px 0 0 15px"))

        # 5. output display tabs.
        self.out_visual = widgets.HTML(value="<div style='color: #757575; padding: 15px;'>Run entity linking to view the interactive document.</div>")
        self.out_details = widgets.HTML(value="<div style='color: #757575; padding: 15px;'>Candidate options and model reasoning will appear here.</div>")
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
            children=[self.out_visual, self.out_details, self.txt_out_embedded, self.txt_out_json, batch_box],
            layout=widgets.Layout(width="100%", margin="12px 0 0 0"),
        )
        self.tabs_output.set_title(0, "Interactive visualizer")
        self.tabs_output.set_title(1, "Disambiguation & reasoning")
        self.tabs_output.set_title(2, "Reconstructed text")
        self.tabs_output.set_title(3, "Raw JSON")
        self.tabs_output.set_title(4, "Batch file processing")

        # assemble complete interface.
        header_html = widgets.HTML(
            "<h2 style='margin: 0 0 4px 0; color: #1a73e8; font-family: sans-serif;'>Local knowledge base GPT entity linker studio</h2>"
            "<p style='margin: 0 0 14px 0; color: #5f6368; font-size: 13px;'>Local knowledge base workflow with standardized multi-model prompt dispatcher, model-gated thinking controls, multi-tier candidate retrieval, and synthesized knowledge base summaries.</p>"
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

        self.btn_run.on_click(self._on_run_linking)
        self.btn_run_batch.on_click(self._on_run_batch)

    def _get_or_create_linker(self) -> GPTEntityLinker:
        """Instantiate or reconfigure the GPTEntityLinker instance based on current widget values."""
        current_cfg = {
            "device": self.dd_device.value,
            "num_gpus": int(self.dd_num_gpus.value) if hasattr(self, "dd_num_gpus") else 1,
            "gemini_model": self.txt_gemini_model.value.strip() if self.dd_device.value == "Google AI Studio (Gemini)" else None,
            "gemini_api_key": self.txt_gemini_api_key.value.strip() or None,
            "hf_model": self.txt_hf_model.value.strip(),
            "load_in_4bit": self.chk_4bit.value,
            "load_in_8bit": self.chk_8bit.value,
            "enable_thinking": self.chk_enable_thinking.value and not self.chk_enable_thinking.disabled,
            "entities_path": self.txt_entities_path.value.strip(),
            "summaries_dir": self.txt_summaries_dir.value.strip(),
            "summary_model": self.txt_summary_model.value.strip() or None,
            "enable_llm_zero_match_fallback": self.chk_zero_match_fallback.value,
            "doc_language": self.txt_doc_language.value.strip() or "auto",
            "max_candidates": self.slider_max_candidates.value,
            "temperature": self.slider_temperature.value,
            "max_new_tokens": self.slider_max_new_tokens.value,
            "context_window_chars": self.slider_context_window.value,
            "ner_engine": self.dd_ner_engine.value if hasattr(self, "dd_ner_engine") else "Auto (language-routed)",
            "ner_language": self.dd_ner_language.value if hasattr(self, "dd_ner_language") else "auto",
            "ner_threshold": float(self.slider_ner_threshold.value) if hasattr(self, "slider_ner_threshold") else 0.45,
            "batch_grouping": self.chk_batch_grouping.value if hasattr(self, "chk_batch_grouping") else True,
            "debug_ui": self.chk_debug_ui.value if hasattr(self, "chk_debug_ui") else self.debug_ui,
            "debug_to_log": self.chk_debug_to_log.value if hasattr(self, "chk_debug_to_log") else self.debug_to_log,
        }

        if current_cfg["device"] in ("cuda", "auto"):
            setup_gpu_device(num_gpus=current_cfg["num_gpus"], debugger=self.debugger)

        reload_keys = {
            "device", "num_gpus", "gemini_model", "gemini_api_key", "hf_model",
            "load_in_4bit", "load_in_8bit", "entities_path", "summaries_dir", "summary_model",
        }
        needs_reload = (
            self.linker is None
            or not self._last_config
            or any(current_cfg.get(k) != self._last_config.get(k) for k in reload_keys)
        )

        if needs_reload:
            if self.linker is not None and hasattr(self.linker, "unload_hf_model"):
                self.linker.unload_hf_model()
            self.linker = GPTEntityLinker(
                entities_path=current_cfg["entities_path"],
                summaries_base_path=current_cfg["summaries_dir"],
                summary_model_name=current_cfg["summary_model"],
                model_name_or_path=current_cfg["hf_model"],
                device=current_cfg["device"],
                num_gpus=current_cfg["num_gpus"],
                load_in_4bit=current_cfg["load_in_4bit"],
                load_in_8bit=current_cfg["load_in_8bit"],
                max_candidates=current_cfg["max_candidates"],
                temperature=current_cfg["temperature"],
                max_new_tokens=current_cfg["max_new_tokens"],
                enable_thinking=current_cfg["enable_thinking"],
                context_window_chars=current_cfg["context_window_chars"],
                gemini_api_key=current_cfg["gemini_api_key"],
                gemini_model=current_cfg["gemini_model"],
                enable_llm_zero_match_fallback=current_cfg["enable_llm_zero_match_fallback"],
                doc_language=current_cfg["doc_language"],
                ner_engine=current_cfg["ner_engine"],
                ner_language=current_cfg["ner_language"],
                ner_threshold=current_cfg["ner_threshold"],
                batch_grouping=current_cfg["batch_grouping"],
                debugger=self.debugger,
                debug_ui=current_cfg["debug_ui"],
                debug_to_log=current_cfg["debug_to_log"],
            )
            self._last_config = current_cfg
        else:
            self.linker.enable_llm_zero_match_fallback = current_cfg["enable_llm_zero_match_fallback"]
            self.linker.doc_language = current_cfg["doc_language"]
            self.linker.max_candidates = current_cfg["max_candidates"]
            self.linker.temperature = current_cfg["temperature"]
            self.linker.max_new_tokens = current_cfg["max_new_tokens"]
            self.linker._requested_enable_thinking = bool(current_cfg["enable_thinking"])
            self.linker.enable_thinking = self.linker.prompt_dispatcher.resolve_enable_thinking(
                requested=bool(current_cfg["enable_thinking"]),
                emit_warning=False,
            )
            self.linker.context_window_chars = current_cfg["context_window_chars"]
            self.linker.ner_engine = current_cfg["ner_engine"]
            self.linker.ner_language = current_cfg["ner_language"]
            self.linker.ner_threshold = current_cfg["ner_threshold"]
            self.linker.batch_grouping = current_cfg["batch_grouping"]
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
        """Execute entity linking in a background thread and populate output tabs."""
        input_text = self.txt_input.value.strip()
        if not input_text:
            self.out_status.value = "<span style='color: #d32f2f;'>Please provide document text to link.</span>"
            return

        self.btn_run.disabled = True
        self.out_status.value = "<span style='color: #1a73e8; font-weight: bold;'>Linking document entities...</span>"

        def run_single_worker():
            try:
                if self.debugger:
                    self.debugger.set_debug_ui(self.chk_debug_ui.value)
                    self.debugger.set_debug_to_log(self.chk_debug_to_log.value)
                    self.debugger.start_session(
                        config=dict(self._last_config or {
                            "device": self.dd_device.value,
                            "num_gpus": int(self.dd_num_gpus.value) if hasattr(self, "dd_num_gpus") else 1,
                            "model": self.txt_hf_model.value if self.dd_device.value != "Google AI Studio (Gemini)" else self.txt_gemini_model.value,
                            "max_candidates": self.slider_max_candidates.value,
                            "temperature": self.slider_temperature.value,
                        }),
                        session_name="interactive_document_linking",
                    )

                linker = self._get_or_create_linker()
                selected_categories = []
                if self.chk_per.value:
                    selected_categories.append("PER")
                if self.chk_loc.value:
                    selected_categories.append("LOC")
                if self.chk_grp.value:
                    selected_categories.append("GRP")

                def progress_cb(cur: int, tot: int, mention: str):
                    self.out_status.value = f"<span style='color: #1a73e8;'>Resolving mention ({cur} of {tot}): {mention}</span>"

                res_json = linker.link_entities(
                    query=input_text,
                    output_format="json",
                    self_detect=self.chk_self_detect.value,
                    entity_types=selected_categories if self.chk_self_detect.value else None,
                    progress_callback=progress_cb,
                )

                self.out_visual.value = self._render_visual_html(res_json)
                self.out_details.value = self._render_details_html(res_json)
                self.txt_out_embedded.value = res_json.get("embedded_text", "")
                self.txt_out_json.value = json.dumps(res_json, indent=2, ensure_ascii=False)
                self._update_ner_fallback_ui(
                    detected_language=res_json.get("detected_language") or linker.last_detected_language,
                    fallback_notice=res_json.get("ner_fallback_notice") or linker.last_ner_fallback_notice,
                    recommended_spacy=res_json.get("recommended_spacy_models") or linker.last_recommended_spacy_models,
                )

                self.out_status.value = (
                    f"<span style='color: #2e7d32; font-weight: bold;'>"
                    f"Completed: {res_json.get('total_entities', 0)} mention(s) processed."
                    f"</span>"
                )
            except Exception as err:
                logger.error(f"Error during interactive entity linking: {err}")
                if self.debugger:
                    self.debugger.log_error("Error during interactive document linking", err)
                self.out_status.value = f"<span style='color: #d32f2f; font-weight: bold;'>Error: {err}</span>"
            finally:
                if self.debugger:
                    self.debugger.close_session()
                self.btn_run.disabled = False

        threading.Thread(target=run_single_worker, daemon=True).start()

    def _on_run_batch(self, _):
        """Execute bulk file or directory linking in a background thread."""
        in_path = self.txt_batch_in.value.strip()
        out_path = self.txt_batch_out.value.strip()
        if not in_path:
            self.lbl_batch_status.value = "<span style='color: #d32f2f;'>Please specify an input path.</span>"
            return

        p = Path(in_path)
        if not p.exists():
            self.lbl_batch_status.value = f"<span style='color: #d32f2f;'>Input path not found: {p}</span>"
            return

        self.btn_run_batch.disabled = True
        self.lbl_batch_status.value = "<span style='color: #1a73e8; font-weight: bold;'>Running batch processing...</span>"

        def run_batch_worker():
            try:
                if self.debugger:
                    self.debugger.set_debug_ui(self.chk_debug_ui.value)
                    self.debugger.set_debug_to_log(self.chk_debug_to_log.value)
                    self.debugger.start_session(
                        config=dict(self._last_config or {
                            "input_path": in_path,
                            "output_path": out_path,
                            "format": self.dd_batch_format.value,
                        }),
                        session_name="batch_file_linking",
                    )

                linker = self._get_or_create_linker()
                fmt = self.dd_batch_format.value
                if p.is_dir():
                    target_out = out_path or str(p / "linked_results")
                    summary = linker.link_directory(
                        input_dir=p,
                        output_dir=target_out,
                        output_format=fmt,
                        self_detect=self.chk_self_detect.value,
                    )
                    self.lbl_batch_status.value = f"<span style='color: #2e7d32; font-weight: bold;'>Batch completed: {summary.get('processed', 0)}/{summary.get('total_files', 0)} files processed.</span>"
                    self._update_ner_fallback_ui(
                        detected_language=linker.last_detected_language,
                        fallback_notice=linker.last_ner_fallback_notice,
                        recommended_spacy=linker.last_recommended_spacy_models,
                    )
                else:
                    target_out = out_path if out_path else None
                    res = linker.link_file(
                        input_file_path=p,
                        output_file_path=target_out,
                        output_format=fmt,
                        self_detect=self.chk_self_detect.value,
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
                    self.debugger.log_error("Error during batch file linking", err)
                self.lbl_batch_status.value = f"<span style='color: #d32f2f;'>Batch error: {err}</span>"
            finally:
                if self.debugger:
                    self.debugger.close_session()
                self.btn_run_batch.disabled = False

        threading.Thread(target=run_batch_worker, daemon=True).start()

    @staticmethod
    def _render_visual_html(res: Dict[str, Any]) -> str:
        """Render interactive HTML badges with links for resolved entities."""
        text = res.get("original_text", "")
        entities = sorted(res.get("entities", []), key=lambda x: x.get("start_char", 0), reverse=True)

        html_out = text
        for ent in entities:
            s = ent.get("start_char", 0)
            e = ent.get("end_char", 0)
            m = ent.get("mention", "")
            qid = ent.get("entity_id", "NIL")
            etype = ent.get("type", "")

            type_badge = f"<span style='background: #e0e0e0; color: #333; font-size: 10px; border-radius: 3px; padding: 1px 4px; margin-right: 3px;'>{etype}</span>" if etype else ""
            if qid != "NIL":
                link_url = f"https://www.wikidata.org/wiki/{qid}"
                badge = (
                    f"<a href='{link_url}' target='_blank' style='background: #1a73e8; color: white; padding: 2px 7px; "
                    f"border-radius: 4px; text-decoration: none; font-size: 13px; font-weight: 500; margin: 0 2px;' "
                    f"title='Resolved: {m} -> {qid}'>{type_badge}{m} <strong>[{qid}]</strong></a>"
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
    def _render_details_html(res: Dict[str, Any]) -> str:
        """Render HTML cards displaying candidate matches and LLM disambiguation reasoning."""
        entities = res.get("entities", [])
        if not entities:
            return "<div style='color: #757575; padding: 15px;'>No entity mentions found.</div>"

        cards = []
        for idx, ent in enumerate(entities, start=1):
            m = ent.get("mention", "")
            etype = ent.get("type", "")
            qid = ent.get("entity_id", "NIL")
            reasoning = ent.get("reasoning", "")
            candidates = ent.get("candidate_details", [])

            qid_badge = (
                f"<span style='background: #1a73e8; color: white; padding: 2px 8px; border-radius: 4px; font-weight: bold;'>{qid}</span>"
                if qid != "NIL"
                else "<span style='background: #757575; color: white; padding: 2px 8px; border-radius: 4px;'>NIL</span>"
            )

            cand_items = []
            for cand in candidates:
                c_id = cand.get("entity_id", "")
                c_desc = cand.get("desc", "")
                c_score = cand.get("match_score", 0.0)
                is_sel = c_id == qid
                highlight = "style='color: #1a73e8; font-weight: bold;'" if is_sel else ""
                cand_items.append(f"<li {highlight}><code>{c_id}</code> (score: {c_score:.2f}): {c_desc}</li>")

            cand_html = f"<ul style='margin: 4px 0 8px 18px; padding: 0;'>{''.join(cand_items)}</ul>" if cand_items else "<p style='color: #757575; margin: 4px 0;'>No candidates retrieved from index (parametric fallback evaluated).</p>"

            card = f"""
            <div style='background: white; border: 1px solid #e0e0e0; border-radius: 8px; padding: 14px; margin-bottom: 12px; font-family: sans-serif; box-shadow: 0 1px 3px rgba(0,0,0,0.05);'>
                <div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;'>
                    <h4 style='margin: 0; color: #202124;'>Mention #{idx}: <span style='color: #1a73e8;'>{m}</span> <span style='font-size: 11px; background: #e8f0fe; color: #1a73e8; padding: 2px 6px; border-radius: 4px;'>{etype}</span></h4>
                    <div>{qid_badge}</div>
                </div>
                <div style='font-size: 12px; color: #5f6368; margin-bottom: 6px;'><strong>Candidates considered:</strong>{cand_html}</div>
                <div style='font-size: 13px; color: #3c4043; line-height: 1.5; background: #f8f9fa; padding: 8px; border-radius: 4px;'><strong>Reasoning:</strong><br/>{reasoning.replace(chr(10), '<br/>')}</div>
            </div>
            """
            cards.append(card)

        return "".join(cards)

    def render(self) -> widgets.VBox:
        """Return the root widget container for display."""
        return self.main_container

    def run(self):
        """Display the complete interactive entity linking interface."""
        display(self.main_container)


def launch_ui() -> LocalKBEntityLinkerUI:
    """Convenience function to instantiate and launch the local knowledge base interactive entity linking studio."""
    app = LocalKBEntityLinkerUI()
    app.run()
    return app


if __name__ == "__main__":
    cli_main()
