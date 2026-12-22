"""Modular named entity recognition (NER) plugin for historical and multilingual texts.

This module provides language identification, model routing, tag alignment to PER,
LOC, and GRP, canonicalization and historical orthographic normalization, backend-specific
windowing with native character offset preservation, and language-grouped batch scheduling.
It supports offline airgapped execution and dynamic fallback to Qwen2.5 (local) or Gemini (cloud).
CLTK is strictly excluded.

How to add a new model backend:
1. Subclass BaseNERBackend and implement load(), unload(), and extract().
   The extract method accepts text, entity_types, min_confidence, and language,
   and returns a list of NERSpan objects.
2. Register your backend or model checkpoint with NERModelRegistry:
   - To route a language to an existing backend type (such as a local Hugging Face folder
     or Hugging Face hub model), call:
         pipeline.registry.set_language_route(
             "it",
             [{"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"}]
         )
   - To register a custom backend instance directly:
         custom_backend = MyCustomBackend(aligner=pipeline.registry.aligner)
         pipeline.registry.register_backend("my_custom_model", custom_backend)
         pipeline.registry.set_language_route(
             "de",
             [{"type": "custom", "key": "my_custom_model"}]
         )

How to add a new tag mapping:
All entity tags are normalized to three canonical tags: 'PER', 'LOC', and 'GRP'.
To map novel model-specific tags (for example from historical corpora or custom tagsets)
to these canonical categories, use TypeAligner.register_mapping:
    pipeline.registry.aligner.register_mapping("STREET", "LOC")
    pipeline.registry.aligner.register_mapping("NOBLE_HOUSE", "GRP")
    pipeline.registry.aligner.register_mapping("RULER", "PER")
Mappings automatically handle standard BIO/BILOU prefixes (such as 'B-STREET', 'I-STREET').

Example of adding a custom Hugging Face model for a new language:
    from NER import get_ner_pipeline

    pipeline = get_ner_pipeline()

    # Map custom tagset labels if the model produces non-standard tags.
    pipeline.registry.aligner.register_mapping("GEOPOLITICAL_UNIT", "LOC")
    pipeline.registry.aligner.register_mapping("FAMILY_DYNASTY", "GRP")

    # Add language routing to point to a local directory or Hugging Face model.
    pipeline.registry.set_language_route(
        "sv",
        [
            {"type": "hf", "model_name_or_path": "KB/bert-base-swedish-cased-ner"},
            {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
        ],
    )

Example of implementing a custom model backend:
    from typing import List, Optional
    from NER import BaseNERBackend, NERSpan, get_ner_pipeline

    class CustomRuleOrMLBackend(BaseNERBackend):
        def __init__(self, aligner=None):
            super().__init__(backend_id="custom_engine")
            self.aligner = aligner

        def load(self) -> None:
            # Load local weights or initialize pipeline.
            self.is_loaded = True

        def unload(self) -> None:
            # Release memory or offload weights.
            self.is_loaded = False

        def extract(
            self,
            text: str,
            entity_types: Optional[List[str]] = None,
            min_confidence: float = 0.45,
            language: str = "en",
        ) -> List[NERSpan]:
            spans = []
            # Extract mentions and map tags through self.aligner.align_tag(raw_tag).
            return spans

    pipeline = get_ner_pipeline()
    pipeline.registry.register_backend("custom_engine", CustomRuleOrMLBackend(aligner=pipeline.registry.aligner))
    pipeline.registry.set_language_route("nl", [{"type": "custom", "key": "custom_engine"}])
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

logger = logging.getLogger(__name__)

# optional dependencies loaded with guarded dynamic imports.
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import transformers
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    from gliner import GLiNER
    GLINER_AVAILABLE = True
except ImportError:
    GLINER_AVAILABLE = False

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    import stanza
    STANZA_AVAILABLE = True
except ImportError:
    STANZA_AVAILABLE = False

try:
    from utilities import gpu_manager
    GPU_MANAGER_AVAILABLE = True
except ImportError:
    GPU_MANAGER_AVAILABLE = False

try:
    import py3langid
    from py3langid.langid import LanguageIdentifier, MODEL_FILE as PY3LANGID_MODEL_FILE
    PY3LANGID_AVAILABLE = True
except ImportError:
    py3langid = None
    LanguageIdentifier = None
    PY3LANGID_MODEL_FILE = None
    PY3LANGID_AVAILABLE = False

try:
    from lingua import IsoCode639_1, IsoCode639_3, LanguageDetectorBuilder
    LINGUA_AVAILABLE = True
except ImportError:
    IsoCode639_1 = None
    IsoCode639_3 = None
    LanguageDetectorBuilder = None
    LINGUA_AVAILABLE = False


# Catalog of official spaCy / LatinCy NER pipeline packages keyed by ISO language code.
SPACY_LANGUAGE_MODELS: Dict[str, List[str]] = {
    "la": ["la_core_web_lg", "la_core_web_sm"],
    "de": ["de_core_news_lg", "de_core_news_md", "de_core_news_sm"],
    "en": ["en_core_web_lg", "en_core_web_md", "en_core_web_sm"],
    "fr": ["fr_core_news_lg", "fr_core_news_md", "fr_core_news_sm"],
    "nl": ["nl_core_news_lg", "nl_core_news_md", "nl_core_news_sm"],
    "it": ["it_core_news_lg", "it_core_news_md", "it_core_news_sm"],
    "es": ["es_core_news_lg", "es_core_news_md", "es_core_news_sm"],
    "pt": ["pt_core_news_lg", "pt_core_news_md", "pt_core_news_sm"],
    "pl": ["pl_core_news_lg", "pl_core_news_md", "pl_core_news_sm"],
    "ru": ["ru_core_news_lg", "ru_core_news_md", "ru_core_news_sm"],
    "el": ["el_core_news_lg", "el_core_news_md", "el_core_news_sm"],
    "da": ["da_core_news_lg", "da_core_news_md", "da_core_news_sm"],
    "sv": ["sv_core_news_lg", "sv_core_news_md", "sv_core_news_sm"],
    "nb": ["nb_core_news_lg", "nb_core_news_md", "nb_core_news_sm"],
    "ca": ["ca_core_news_lg", "ca_core_news_md", "ca_core_news_sm"],
    "uk": ["uk_core_news_lg", "uk_core_news_md", "uk_core_news_sm"],
    "ro": ["ro_core_news_lg", "ro_core_news_md", "ro_core_news_sm"],
    "hr": ["hr_core_news_lg", "hr_core_news_md", "hr_core_news_sm"],
    "lt": ["lt_core_news_lg", "lt_core_news_md", "lt_core_news_sm"],
    "fi": ["fi_core_news_lg", "fi_core_news_md", "fi_core_news_sm"],
    "sl": ["sl_core_news_lg", "sl_core_news_md", "sl_core_news_sm"],
    "mk": ["mk_core_news_lg", "mk_core_news_md", "mk_core_news_sm"],
    "ja": ["ja_core_news_lg", "ja_core_news_md", "ja_core_news_sm"],
    "zh": ["zh_core_web_lg", "zh_core_web_md", "zh_core_web_sm"],
    "ko": ["ko_core_news_lg", "ko_core_news_md", "ko_core_news_sm"],
}


def is_spacy_model_installed(model_name: str) -> bool:
    """Return True if a spaCy pipeline package is installed in the current environment."""
    if not SPACY_AVAILABLE or not model_name:
        return False
    try:
        return bool(spacy.util.is_package(model_name))
    except Exception:
        return False


def get_recommended_spacy_models(language: str) -> List[str]:
    """Return recommended spaCy pipeline package names for a given ISO language code."""
    lang = (language or "").strip().lower()
    if not lang:
        return []
    return list(SPACY_LANGUAGE_MODELS.get(lang, []))


def get_installed_spacy_model_for_language(language: str) -> Optional[str]:
    """Return the highest-capacity installed spaCy package for the given language, if any."""
    for pkg in get_recommended_spacy_models(language):
        if is_spacy_model_installed(pkg):
            return pkg
    return None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class NERSpan:
    """Class representing an extracted and aligned named entity mention span."""

    mention: str
    canonical_name: str
    type: str  # strictly PER, LOC, or GRP
    start_char: int
    end_char: int
    confidence: float = 1.0
    source_model: str = ""
    raw_tag: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert mention span to a standard dictionary format."""
        return {
            "mention": self.mention,
            "canonical_name": self.canonical_name,
            "type": self.type,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "confidence": round(self.confidence, 4),
            "source_model": self.source_model,
            "raw_tag": self.raw_tag,
        }


@dataclass
class DocumentNERResult:
    """Class representing the complete named entity recognition result for a document."""

    document_id: str
    text: str
    detected_language: str
    language_confidence: float
    model_used: str
    spans: List[NERSpan] = field(default_factory=list)
    detector_backend: str = ""
    fallback_notice: Optional[str] = None
    recommended_spacy_models: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert document result to dictionary."""
        return {
            "document_id": self.document_id,
            "detected_language": self.detected_language,
            "language_confidence": round(self.language_confidence, 4),
            "detector_backend": self.detector_backend,
            "model_used": self.model_used,
            "fallback_notice": self.fallback_notice,
            "recommended_spacy_models": list(self.recommended_spacy_models),
            "total_entities": len(self.spans),
            "spans": [s.to_dict() for s in self.spans],
        }


@dataclass
class BatchDocumentInput:
    """Class representing an input document queued for batch processing."""

    document_id: str
    text: str
    forced_language: Optional[str] = None
    file_path: Optional[Union[str, Path]] = None


# ---------------------------------------------------------------------------
# Greek polytonic adapter
# ---------------------------------------------------------------------------

_CSI_ESCAPE_RE = re.compile(r"(?:\x1b\[|\[)\d+(?:;\d+)+[u~ABCDEFGHJKSTfm]")


def _sanitize_control_and_escape_1to1(text: str) -> str:
    """Replace vertical tabs, form feeds, and terminal CSI paste artifacts 1-to-1 preserving offsets."""
    if not text:
        return ""
    res = text.replace("\x0b", "\n").replace("\x0c", "\n")
    res = _CSI_ESCAPE_RE.sub(lambda m: " " * len(m.group(0)), res)
    assert len(res) == len(text), "Control/escape sanitization altered text length."
    return res


class GreekPolytonicAdapter:
    """Adapter providing 1-to-1 length-preserving polytonic Greek normalization.

    Classical, Byzantine, Early Modern, and Katharevousa Greek texts (1400s to 1970s)
    frequently use polytonic diacritics (smooth/rough breathings, acute, grave,
    circumflex, iota subscript). This adapter flattens polytonic Greek codepoints
    into monotonic equivalents on a strict 1-to-1 character basis so the string length
    and character offsets remain 100% identical when mapping back to original text.
    """

    _POLYTONIC_MAP: Dict[str, str] = {
        # lowercase alpha variants
        "ἀ": "α", "ἁ": "α", "ἂ": "α", "ἃ": "α", "ἄ": "α", "ἅ": "α", "ἆ": "α", "ἇ": "α",
        "ὰ": "α", "ά": "α", "ᾀ": "α", "ᾁ": "α", "ᾂ": "α", "ᾃ": "α", "ᾄ": "α", "ᾅ": "α",
        "ᾆ": "α", "ᾇ": "α", "ᾲ": "α", "ᾳ": "α", "ᾴ": "α", "ᾶ": "α", "ᾷ": "α", "ᾰ": "α", "ᾱ": "α",
        # uppercase alpha variants
        "Ἀ": "Α", "Ἁ": "Α", "Ἂ": "Α", "Ἃ": "Α", "Ἄ": "Α", "Ἅ": "Α", "Ἆ": "Α", "Ἇ": "Α",
        "ᾈ": "Α", "ᾉ": "Α", "ᾊ": "Α", "ᾋ": "Α", "ᾌ": "Α", "ᾍ": "Α", "ᾎ": "Α", "ᾏ": "Α",
        "Ᾰ": "Α", "Ᾱ": "Α", "Ὰ": "Α", "Ά": "Α", "ᾼ": "Α",
        # epsilon variants
        "ἐ": "ε", "ἑ": "ε", "ἒ": "ε", "ἓ": "ε", "ἔ": "ε", "ἕ": "ε", "ὲ": "ε", "έ": "ε",
        "Ἐ": "Ε", "Ἑ": "Ε", "Ἒ": "Ε", "Ἓ": "Ε", "Ἔ": "Ε", "Ἕ": "Ε", "Ὲ": "Ε", "Έ": "Ε",
        # eta variants
        "ἠ": "η", "ἡ": "η", "ἢ": "η", "ἣ": "η", "ἤ": "η", "ἥ": "η", "ἦ": "η", "ἧ": "η",
        "ὴ": "η", "ή": "η", "ᾐ": "η", "ᾑ": "η", "ᾒ": "η", "ᾓ": "η", "ᾔ": "η", "ᾕ": "η",
        "ᾖ": "η", "ᾗ": "η", "ῂ": "η", "ῃ": "η", "ῄ": "η", "ῆ": "η", "ῇ": "η",
        "Ἠ": "Η", "Ἡ": "Η", "Ἢ": "Η", "Ἣ": "Η", "Ἤ": "Η", "Ἥ": "Η", "Ἦ": "Η", "Ἧ": "Η",
        "ᾘ": "Η", "ᾙ": "Η", "ᾚ": "Η", "ᾛ": "Η", "ᾜ": "Η", "ᾝ": "Η", "ᾞ": "Η", "ᾟ": "Η",
        "Ὴ": "Η", "Ή": "Η", "ῌ": "Η",
        # iota variants
        "ἰ": "ι", "ἱ": "ι", "ἲ": "ι", "ἳ": "ι", "ἴ": "ι", "ἵ": "ι", "ἶ": "ι", "ἷ": "ι",
        "ὶ": "ι", "ί": "ι", "ῐ": "ι", "ῑ": "ι", "ῒ": "ι", "ΐ": "ι", "ῖ": "ι", "ῗ": "ι",
        "Ἰ": "Ι", "Ἱ": "Ι", "Ἲ": "Ι", "Ἳ": "Ι", "Ἴ": "Ι", "Ἵ": "Ι", "Ἶ": "Ι", "Ἷ": "Ι",
        "Ῐ": "Ι", "Ῑ": "Ι", "Ὶ": "Ι", "Ί": "Ι",
        # omicron variants
        "ὀ": "ο", "ὁ": "ο", "ὂ": "ο", "ὃ": "ο", "ὄ": "ο", "ὅ": "ο", "ὸ": "ο", "ό": "ο",
        "Ὀ": "Ο", "Ὁ": "Ο", "Ὂ": "Ο", "Ὃ": "Ο", "Ὄ": "Ο", "Ὅ": "Ο", "Ὸ": "Ο", "Ό": "Ο",
        # upsilon variants
        "ὐ": "υ", "ὑ": "υ", "ὒ": "υ", "ὓ": "υ", "ὔ": "υ", "ὕ": "υ", "ὖ": "υ", "ὗ": "υ",
        "ὺ": "υ", "ύ": "υ", "ῠ": "υ", "ῡ": "υ", "ῢ": "υ", "ΰ": "υ", "ῦ": "υ", "ῧ": "υ",
        "Ὑ": "Υ", "Ὓ": "Υ", "Ὕ": "Υ", "Ὗ": "Υ", "Ῠ": "Υ", "Ῡ": "Υ", "Ὺ": "Υ", "Ύ": "Υ",
        # omega variants
        "ὠ": "ω", "ὡ": "ω", "ὢ": "ω", "ὣ": "ω", "ὤ": "ω", "ὥ": "ω", "ὦ": "ω", "ὧ": "ω",
        "ὼ": "ω", "ώ": "ω", "ᾠ": "ω", "ᾡ": "ω", "ᾢ": "ω", "ᾣ": "ω", "ᾤ": "ω", "ᾥ": "ω",
        "ᾦ": "ω", "ᾧ": "ω", "ῲ": "ω", "ῳ": "ω", "ῴ": "ω", "ῶ": "ω", "ῷ": "ω",
        "Ὠ": "Ω", "Ὡ": "Ω", "Ὢ": "Ω", "Ὣ": "Ω", "Ὤ": "Ω", "Ὥ": "Ω", "Ὦ": "Ω", "Ὧ": "Ω",
        "ᾨ": "Ω", "ᾩ": "Ω", "ᾪ": "Ω", "ᾫ": "Ω", "ᾬ": "Ω", "ᾭ": "Ω", "ᾮ": "Ω", "ᾯ": "Ω",
        "Ὼ": "Ω", "Ώ": "Ω", "ῼ": "Ω",
        # rho variants
        "ῤ": "ρ", "ῥ": "ρ", "Ῥ": "Ρ",
    }

    _MONOTONIC_ACCENTED_MAP: Dict[str, str] = {
        # lowercase alpha with acute/grave/circumflex -> ά; others -> α
        "ἀ": "α", "ἁ": "α", "ἂ": "ά", "ἃ": "ά", "ἄ": "ά", "ἅ": "ά", "ἆ": "ά", "ἇ": "ά",
        "ὰ": "ά", "ά": "ά", "ᾀ": "α", "ᾁ": "α", "ᾂ": "ά", "ᾃ": "ά", "ᾄ": "ά", "ᾅ": "ά",
        "ᾆ": "ά", "ᾇ": "ά", "ᾲ": "ά", "ᾳ": "α", "ᾴ": "ά", "ᾶ": "ά", "ᾷ": "ά", "ᾰ": "α", "ᾱ": "α",
        "Ἀ": "Α", "Ἁ": "Α", "Ἂ": "Ά", "Ἃ": "Ά", "Ἄ": "Ά", "Ἅ": "Ά", "Ἆ": "Ά", "Ἇ": "Ά",
        "ᾈ": "Α", "ᾉ": "Α", "ᾊ": "Ά", "ᾋ": "Ά", "ᾌ": "Ά", "ᾍ": "Ά", "ᾎ": "Ά", "ᾏ": "Ά",
        "Ᾰ": "Α", "Ᾱ": "Α", "Ὰ": "Ά", "Ά": "Ά", "ᾼ": "Α",
        # epsilon
        "ἐ": "ε", "ἑ": "ε", "ἒ": "έ", "ἓ": "έ", "ἔ": "έ", "ἕ": "έ", "ὲ": "έ", "έ": "έ",
        "Ἐ": "Ε", "Ἑ": "Ε", "Ἒ": "Έ", "Ἓ": "Έ", "Ἔ": "Έ", "Ἕ": "Έ", "Ὲ": "Έ", "Έ": "Έ",
        # eta
        "ἠ": "η", "ἡ": "η", "ἢ": "ή", "ἣ": "ή", "ἤ": "ή", "ἥ": "ή", "ἦ": "ή", "ἧ": "ή",
        "ὴ": "ή", "ή": "ή", "ᾐ": "η", "ᾑ": "η", "ᾒ": "ή", "ᾓ": "ή", "ᾔ": "ή", "ᾕ": "ή",
        "ᾖ": "ή", "ᾗ": "ή", "ῂ": "ή", "ῃ": "η", "ῄ": "ή", "ῆ": "ή", "ῇ": "ή",
        "Ἠ": "Η", "Ἡ": "Η", "Ἢ": "Ή", "Ἣ": "Ή", "Ἤ": "Ή", "Ἥ": "Ή", "Ἦ": "Ή", "Ἧ": "Ή",
        "ᾘ": "Η", "ᾙ": "Η", "ᾚ": "Ή", "ᾛ": "Ή", "ᾜ": "Ή", "ᾝ": "Ή", "ᾞ": "Ή", "ᾟ": "Ή",
        "Ὴ": "Ή", "Ή": "Ή", "ῌ": "Η",
        # iota
        "ἰ": "ι", "ἱ": "ι", "ἲ": "ί", "ἳ": "ί", "ἴ": "ί", "ἵ": "ί", "ἶ": "ί", "ἷ": "ί",
        "ὶ": "ί", "ί": "ί", "ῐ": "ι", "ῑ": "ι", "ῒ": "ΐ", "ΐ": "ΐ", "ῖ": "ί", "ῗ": "ΐ",
        "Ἰ": "Ι", "Ἱ": "Ι", "Ἲ": "Ί", "Ἳ": "Ί", "Ἴ": "Ί", "Ἵ": "Ί", "Ἶ": "Ί", "Ἷ": "Ί",
        "Ῐ": "Ι", "Ῑ": "Ι", "Ὶ": "Ί", "Ί": "Ί",
        # omicron
        "ὀ": "ο", "ὁ": "ο", "ὂ": "ό", "ὃ": "ό", "ὄ": "ό", "ὅ": "ό", "ὸ": "ό", "ό": "ό",
        "Ὀ": "Ο", "Ὁ": "Ο", "Ὂ": "Ό", "Ὃ": "Ό", "Ὄ": "Ό", "Ὅ": "Ό", "Ὸ": "Ό", "Ό": "Ό",
        # upsilon
        "ὐ": "υ", "ὑ": "υ", "ὒ": "ύ", "ὓ": "ύ", "ὔ": "ύ", "ὕ": "ύ", "ὖ": "ύ", "ὗ": "ύ",
        "ὺ": "ύ", "ύ": "ύ", "ῠ": "υ", "ῡ": "υ", "ῢ": "ΰ", "ΰ": "ΰ", "ῦ": "ύ", "ῧ": "ΰ",
        "Ὑ": "Υ", "Ὓ": "Υ", "Ὕ": "Ύ", "Ὗ": "Ύ", "Ῠ": "Υ", "Ῡ": "Υ", "Ὺ": "Ύ", "Ύ": "Ύ",
        # omega
        "ὠ": "ω", "ὡ": "ω", "ὢ": "ώ", "ὣ": "ώ", "ὤ": "ώ", "ὥ": "ώ", "ὦ": "ώ", "ὧ": "ώ",
        "ὼ": "ώ", "ώ": "ώ", "ᾠ": "ω", "ᾡ": "ω", "ᾢ": "ώ", "ᾣ": "ώ", "ᾤ": "ώ", "ᾥ": "ώ",
        "ᾦ": "ώ", "ᾧ": "ώ", "ῲ": "ώ", "ῳ": "ω", "ῴ": "ώ", "ῶ": "ώ", "ῷ": "ώ",
        "Ὠ": "Ω", "Ὡ": "Ω", "Ὢ": "Ώ", "Ὣ": "Ώ", "Ὤ": "Ώ", "Ὥ": "Ώ", "Ὦ": "Ώ", "Ὧ": "Ώ",
        "ᾨ": "Ω", "ᾩ": "Ω", "ᾪ": "Ώ", "ᾫ": "Ώ", "ᾬ": "Ώ", "ᾭ": "Ώ", "ᾮ": "Ώ", "ᾯ": "Ώ",
        "Ὼ": "Ώ", "Ώ": "Ώ", "ῼ": "Ω",
        # rho
        "ῤ": "ρ", "ῥ": "ρ", "Ῥ": "Ρ",
    }

    _ALL_CAPS_GREEK_RE = re.compile(r"\b[\u0391-\u03a9]{2,}\b")

    @classmethod
    def normalize_monotonic_1to1(cls, text: str) -> str:
        """Flatten polytonic Greek characters to monotonic forms preserving string length exactly."""
        if not text:
            return ""
        out_chars: List[str] = []
        for ch in text:
            out_chars.append(cls._POLYTONIC_MAP.get(ch, ch))
        norm = "".join(out_chars)
        # assertion ensures character offsets in the normalized text directly index original text.
        assert len(norm) == len(text), "Polytonic normalization altered text length."
        return norm

    @classmethod
    def to_monotonic_accented_1to1(cls, text: str) -> str:
        """Convert polytonic Greek to modern monotonic Greek with tonos and title-cased ALL-CAPS tokens."""
        if not text:
            return ""
        out_chars = [cls._MONOTONIC_ACCENTED_MAP.get(ch, ch) for ch in text]
        norm = "".join(out_chars)
        norm = cls._ALL_CAPS_GREEK_RE.sub(lambda m: m.group(0)[0] + m.group(0)[1:].lower(), norm)
        assert len(norm) == len(text), "Accented monotonic normalization altered text length."
        return norm

    @classmethod
    def is_polytonic(cls, text: str) -> bool:
        """Check whether text contains characteristic polytonic Greek codepoints."""
        if not text:
            return False
        # Greek extended Unicode block is U+1F00 through U+1FFF.
        for ch in text:
            cp = ord(ch)
            if 0x1F00 <= cp <= 0x1FFF:
                return True
        return False


# ---------------------------------------------------------------------------
# Plug-and-play language adapters and mixed-script segmentation
# ---------------------------------------------------------------------------

class BaseLanguageAdapter:
    """Base hook for language-specific 1-to-1 text preparation, span filtering, and canonicalization."""

    language_code: str = "default"

    def prepare_text(self, text: str) -> str:
        """Transform text strictly 1-to-1 in character length before NER inference."""
        return _sanitize_control_and_escape_1to1(text)

    def filter_span(self, text: str, span: NERSpan) -> bool:
        """Return True to keep a candidate span or False to discard language-specific noise."""
        return True

    def postprocess_spans(
        self,
        text: str,
        spans: List[NERSpan],
        allowed_types: Set[str],
        source_model: str = "",
        min_confidence: float = 0.45,
    ) -> List[NERSpan]:
        """Apply language-specific span cleanup, splitting, or high-precision recovery."""
        return spans

    def canonicalize(
        self,
        surface: str,
        entity_type: str,
        lemma: Optional[str] = None,
    ) -> Optional[str]:
        """Return a language-specific canonical name, or None to use the default canonicalizer."""
        return None

    def llm_prompt_hint(self) -> str:
        """Return optional language-specific instructions for LLM fallback extraction."""
        return ""


class GreekLanguageAdapter(BaseLanguageAdapter):
    """Language adapter for Classical, Byzantine, and Modern Greek."""

    language_code: str = "grc"

    _GREEK_WORD_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]+")
    _GREEK_STOP_WORDS: Set[str] = {
        "και", "καί", "αλλα", "αλλά", "μεν", "μέν", "δε", "δέ", "γαρ", "γάρ", "ουν", "ούν",
        "ου", "ού", "ουκ", "ούκ", "ουχ", "ούχ", "μη", "μή", "τι", "τί", "τις", "τίς",
        "τουτο", "τούτο", "ταυτα", "ταύτα", "αυτος", "αυτός", "ειτα", "είτα", "πως", "πώς",
        "προς", "πρός", "περι", "περί", "εν", "έν", "εις", "είς", "εκ", "έκ", "εξ", "έξ",
        "απο", "από", "παρα", "παρά", "μετα", "μετά", "κατα", "κατά", "υπερ", "υπέρ", "υπο", "υπό",
        "δια", "διά", "επι", "επί", "ο", "ό", "η", "ή", "το", "τό", "οι", "αι", "τα", "τά",
        "των", "τους", "τούς", "τας", "τάς", "τοις", "τοίς", "ταις", "ταίς", "του", "τού",
        "της", "τής", "τον", "τόν", "την", "τήν", "τω", "τώ", "τη", "τή", "ει", "εί",
        "εαν", "εάν", "αν", "άν", "οτι", "ότι", "ως", "ώς", "ωσπερ", "ώσπερ", "οτε", "ότε",
        "οπου", "όπου", "ενθα", "ένθα", "ενταυθα", "ενταύθα", "παλιν", "πάλιν", "πολυ", "πολύ",
        "πολλα", "πολλά", "επει", "επεί", "ομως", "όμως", "ουδ", "ούδ", "ουδε", "ουδέ",
        "ουκουν", "ούκουν", "αρα", "άρα", "ιδε", "ίδε", "ορα", "όρα", "διο", "διό",
        "εγω", "εγώ", "συ", "σύ", "ημεις", "ημείς", "υμεις", "υμείς", "νυν", "νύν",
        "εξεστιν", "οιδα", "οίδα", "οιμαι", "οίμαι", "ετι", "έτι", "να", "ναι", "ναί",
    }
    _SPATIAL_PREPS: Set[str] = {"εις", "εν", "εξ", "εκ", "απο", "απ", "προς", "κατα", "παρα"}
    _SENTENCE_BREAK_CHARS: Set[str] = {".", ";", "·", "·", ":", "!", "?", "\n", "\r", "\x0b", "\x0c"}
    _QUOTE_OPEN_CHARS: Set[str] = {'"', "«", "“", "‘", "'"}
    _DENOMINAL_RE = re.compile(r"(?:ικως|ικον|ικα)$")

    def prepare_text(self, text: str) -> str:
        """Flatten polytonic Greek codepoints 1-to-1 and title-case ALL-CAPS tokens."""
        cleaned = _sanitize_control_and_escape_1to1(text)
        mono = GreekPolytonicAdapter.normalize_monotonic_1to1(cleaned)
        mono = GreekPolytonicAdapter._ALL_CAPS_GREEK_RE.sub(
            lambda m: m.group(0)[0] + m.group(0)[1:].lower(),
            mono,
        )
        assert len(mono) == len(text), "Greek prepare_text altered text length."
        return mono

    @classmethod
    def _is_greek_stop_or_denominal(cls, word: str) -> bool:
        """Return True if a Greek token is a stop word or denominal adverb/adjective."""
        if len(word) <= 1:
            return True
        if word.isupper() and len(word) >= 2:
            flat = GreekPolytonicAdapter.normalize_monotonic_1to1(word).lower()
            if flat in cls._GREEK_STOP_WORDS:
                return True
        accented_low = GreekPolytonicAdapter.to_monotonic_accented_1to1(word).lower()
        flat_low = GreekPolytonicAdapter.normalize_monotonic_1to1(word).lower()
        if accented_low in cls._GREEK_STOP_WORDS:
            return True
        # Reject unaccented/sentence-initial non-acute function words when flat form matches,
        # but preserve distinct proper nouns such as Δία vs διά.
        if flat_low in cls._GREEK_STOP_WORDS and accented_low == flat_low:
            return True
        if word.startswith(("Δι", "Δί")) and flat_low == "δια" and accented_low == "δία":
            return False
        if cls._DENOMINAL_RE.search(flat_low) and len(flat_low) >= 6:
            return True
        return False

    def filter_span(self, text: str, span: NERSpan) -> bool:
        """Discard 1-char Greek spans, ALL-CAPS particles, stop words, and denominal adjectives."""
        mention = span.mention.strip()
        if len(mention) <= 1:
            return False
        tokens = [t for t in mention.split() if t]
        if not tokens:
            return False
        if len(tokens) == 1 and self._GREEK_WORD_RE.fullmatch(tokens[0]):
            if tokens[0].isupper() and self._is_greek_stop_or_denominal(tokens[0]):
                return False
            if self._is_greek_stop_or_denominal(tokens[0]):
                return False
        return True

    @classmethod
    def _restore_greek_nominative(cls, token: str, entity_type: str) -> str:
        """Conservatively restore monotonic oblique Greek proper-noun tokens to nominative."""
        if not token or len(token) < 5:
            return token
        low = token.lower()
        if entity_type == "PER":
            if low.endswith(("αιε", "αιῳ", "αιω", "αιον", "αιου")) and len(token) >= 6:
                if low.endswith(("αιε", "αιω", "αιῳ")):
                    return token[:-1] + "ος"
                return token[:-2] + "ος"
            if low.endswith("εως") and len(token) >= 6:
                return token[:-3] + "ευς"
            if low.endswith(("ου", "ον")) and len(token) >= 6:
                return token[:-2] + "ος"
            if low.endswith(("ω", "ε")) and len(token) >= 6:
                return token[:-1] + "ος"
        elif entity_type == "LOC":
            if low.endswith(("ιαν", "ιας")) and len(token) >= 5:
                return token[:-1]
        elif entity_type == "GRP":
            if low.endswith("οις") and len(token) >= 6:
                return token[:-1]
            if low.endswith("ους") and len(token) >= 6:
                return token[:-3] + "οι"
        return token

    def canonicalize(
        self,
        surface: str,
        entity_type: str,
        lemma: Optional[str] = None,
    ) -> Optional[str]:
        """Normalize polytonic diacritics and restore nominative forms in Greek canonical names."""
        base = lemma.strip() if (lemma and lemma.strip()) else surface.strip()
        if not base:
            return None
        cleaned = Canonicalizer.normalize_historical_orthography(base)
        if lemma and lemma.strip() and surface and surface[0].isupper() and cleaned and cleaned[0].islower():
            cleaned = cleaned[0].upper() + cleaned[1:]
        mono = GreekPolytonicAdapter.normalize_monotonic_1to1(cleaned)
        if lemma and lemma.strip():
            return mono
        parts = mono.split()
        if not parts:
            return mono
        out_parts: List[str] = []
        for idx, part in enumerate(parts):
            if part and part[0].isupper() and len(part) > 1 and part.isupper():
                part = part[0] + part[1:].lower()
            if idx == len(parts) - 1 or entity_type == "PER":
                part = self._restore_greek_nominative(part, entity_type)
            out_parts.append(part)
        return " ".join(out_parts)

    @classmethod
    def _preceded_by_sentence_break(cls, text: str, start: int) -> bool:
        """Return True if position start is at segment/sentence/quote boundary."""
        i = start - 1
        saw_quote = False
        while i >= 0:
            ch = text[i]
            if ch in (" ", "\t"):
                i -= 1
                continue
            if ch in cls._QUOTE_OPEN_CHARS:
                saw_quote = True
                i -= 1
                continue
            if ch in cls._SENTENCE_BREAK_CHARS:
                return True
            if saw_quote and ch in (",", "·", "·", ":"):
                return True
            return False
        return True

    def postprocess_spans(
        self,
        text: str,
        spans: List[NERSpan],
        allowed_types: Set[str],
        source_model: str = "",
        min_confidence: float = 0.45,
    ) -> List[NERSpan]:
        """Recover mid-clause capitalized proper nouns in polytonic/Humanist Greek missed by statistical models."""
        if not text or not GreekPolytonicAdapter.is_polytonic(text):
            return spans

        # Collect capitalized Greek token matches (Title Case, >= 2 chars).
        tokens = list(self._GREEK_WORD_RE.finditer(text))
        if not tokens:
            return spans

        def _is_cap_prop_token(tok_str: str) -> bool:
            return (
                len(tok_str) >= 2
                and tok_str[0].isupper()
                and any(c.islower() for c in tok_str[1:])
                and not self._is_greek_stop_or_denominal(tok_str)
            )

        # Group contiguous capitalized Greek tokens (separated only by spaces).
        groups: List[Tuple[int, int, str, int]] = []
        g_start: Optional[int] = None
        g_end: int = 0
        g_first_tok_idx: int = 0
        for t_idx, m in enumerate(tokens):
            w = m.group(0)
            if _is_cap_prop_token(w):
                if g_start is not None and text[g_end:m.start()].strip() == "" and "\n" not in text[g_end:m.start()]:
                    g_end = m.end()
                else:
                    if g_start is not None:
                        groups.append((g_start, g_end, text[g_start:g_end], g_first_tok_idx))
                    g_start = m.start()
                    g_end = m.end()
                    g_first_tok_idx = t_idx
            else:
                if g_start is not None:
                    groups.append((g_start, g_end, text[g_start:g_end], g_first_tok_idx))
                    g_start = None
        if g_start is not None:
            groups.append((g_start, g_end, text[g_start:g_end], g_first_tok_idx))

        if not groups:
            return spans

        # First pass: determine mid-clause occurrences and known stems.
        mid_clause_flags: List[bool] = [not self._preceded_by_sentence_break(text, gs) for gs, _, _, _ in groups]
        known_mid_stems: Set[str] = set()
        for (gs, ge, g_str, _), is_mid in zip(groups, mid_clause_flags):
            if is_mid:
                flat = GreekPolytonicAdapter.normalize_monotonic_1to1(g_str).lower()
                known_mid_stems.add(flat[: max(4, len(flat) - 2)])

        recovered: List[NERSpan] = []
        for (gs, ge, g_str, first_t_idx), is_mid in zip(groups, mid_clause_flags):
            flat_g = GreekPolytonicAdapter.normalize_monotonic_1to1(g_str).lower()
            stem_key = flat_g[: max(4, len(flat_g) - 2)]
            if not is_mid and stem_key not in known_mid_stems:
                continue

            # Classify PER / LOC / GRP using local preceding tokens and inflection.
            prev_words = [
                GreekPolytonicAdapter.normalize_monotonic_1to1(tokens[k].group(0)).lower()
                for k in range(max(0, first_t_idx - 2), first_t_idx)
            ]
            last_flat = flat_g.split()[-1]
            ent_type = "PER"
            if any(pw in self._SPATIAL_PREPS for pw in prev_words) and last_flat.endswith(("ια", "ιαν", "ιας", "ια", "αις")):
                ent_type = "LOC"
            elif (
                len(flat_g.split()) == 1
                and last_flat.endswith(("ων", "οις", "ους"))
                and not any(pw in {"ο", "του", "τον", "τω", "περι", "μετα"} for pw in prev_words[-1:])
            ):
                # Plural ethnonym / group inflection (e.g., Ἀρεοπαγιτῶν, Γερμανῶν, Ῥωμαίοις).
                if last_flat.endswith(("ιτων", "ανων", "αιοις", "αιους")):
                    ent_type = "GRP"

            if ent_type not in allowed_types:
                continue

            canonical = Canonicalizer.build_canonical_name(g_str, ent_type, self.language_code, adapter=self)
            recovered.append(
                NERSpan(
                    mention=g_str,
                    canonical_name=canonical,
                    type=ent_type,
                    start_char=gs,
                    end_char=ge,
                    confidence=max(min_confidence, 0.85),
                    source_model=f"{source_model}+grc_proper" if source_model else "grc_proper",
                    raw_tag=ent_type,
                )
            )

        if not recovered:
            return spans
        # Prefer existing neural spans when overlapping; deduplicate cleanly.
        combined = list(spans) + recovered
        return SpanHygiene.deduplicate_overlapping_spans(combined)


class LatinTextAdapter(BaseLanguageAdapter):
    """Plug-and-play adapter for Classical, Medieval, and Neo-Latin texts."""

    language_code: str = "la"

    _ROMAN_NUMERAL_RE = re.compile(r"^(?:[IVXLCDM]+\.)*[IVXLCDM]+\.?$")
    _ALL_CAPS_WORD_RE = re.compile(r"\b[A-Z]{2,}\b")
    _INITIAL_VOCALIC_V_RE = re.compile(r"\b([vV])([bcdfghjklmnpqrstvwxzBCDFGHJKLMNPQRSTVWXZ])")
    _INTERVOCALIC_U_RE = re.compile(r"(?<![iI])(?<=[aeiouyAEIOUY])u(?=[aeiouyAEIOUY])")
    _POST_LIQUID_U_RE = re.compile(r"(?<=[rR])u(?=[aeioAEIO])")
    _ANGLE_BOUNDED_WORD_RE = re.compile(r"<([A-Za-z][A-Za-z.\s]{1,60})>")

    _EPISTOLARY_NOISE: Set[str] = {
        "s", "d", "p", "sd", "spd", "sp", "s.d", "s.p.d", "s. d", "s. p. d",
        "rot", "an", "kal", "id", "non", "etc",
    }

    _LOWERCASE_ALL_CAPS: Set[str] = {"SVO", "SVA", "SVIS", "IDEM", "EIDEM"}

    _LATIN_STOP_SPANS: Set[str] = {
        "vale", "quid", "nam", "sed", "ergo", "at", "tum", "et", "nunc",
        "itaque", "quare", "quod", "cum", "dum", "si", "ut", "vt", "ne",
        "quam", "quia", "ohe", "imo", "immo", "verum", "enim", "autem",
        "tamen", "quidem", "igitur", "porro", "caeterum", "ceterum",
        "denique", "proinde", "quanquam", "quamquam", "etenim", "praeterea",
        "preterea", "postremo", "tandem", "hactenus", "nimirum", "scilicet",
        "videlicet", "age", "eia", "ecce", "heus", "hui", "nae", "item",
        "ibidem", "ibi", "hic", "hinc", "illic", "illinc", "istinc",
        "quibus", "quorum", "quarum", "quas", "quos", "quem", "cuius",
        "huius", "eius", "eorum", "earum", "ipsius", "meum", "tuum", "suum",
        "idem", "eidem", "suo", "sua", "suis", "svo", "salutem", "plurimam",
        "dicit", "vidi", "inquis", "inquit", "crebrius", "superioribus",
        "expectatissimas", "identidem", "seculum", "principe", "principi",
        "domina", "abbas", "abbati", "calend", "calen", "octobr", "decembres",
        "iunias", "iulias", "augusti", "anno",
    }

    # Short 3rd-declension -o nominatives that must not be rewritten to -us.
    _KEEP_FINAL_O: Set[str] = {
        "cicero", "plato", "cato", "nero", "zeno", "varro", "maro", "scipio",
        "naso", "strabo", "philo", "apollo", "juno", "dido", "sappho",
        "milo", "tiro", "varo",
    }

    # Masculine Greek/Latin first names ending in -as whose dative/genitive ends in -ae.
    _DATIVE_AE_TO_AS: Set[str] = {
        "thomae", "aeneae", "lucae", "andreae", "nicolae", "mathiae", "matthiae",
        "barnabae", "eliae", "isaiae", "jeremiae", "hieremiae",
    }

    # Standard Latin praenomen abbreviations that preserve dative/nominative grouping.
    _PRAENOMEN_INITIALS: Set[str] = {"m.", "c.", "l.", "p.", "q.", "t.", "cn.", "sex.", "ser.", "ti.", "a.", "d.", "sp."}

    _SALUTATION_HEADER_RE = re.compile(
        r"^[ \t]*"
        r"([A-Za-z.<>]+(?:[ \t]+[A-Za-z.<>]+)*?)"
        r"(?:[ \t]+(?:SVO|suo|SVA|sua))?"
        r"[ \t]+(?:S\.\s*(?:P\.\s*)?D\.|S\.|salutem(?:\s+plurimam)?\s+dicit\.?)",
        re.MULTILINE,
    )
    _ALL_CAPS_HEADER_DOT_RE = re.compile(
        r"^[ \t]*([A-Z<>]{2,}(?:[ \t]+[A-Z<>]{2,})+)\s*\.",
        re.MULTILINE,
    )

    @classmethod
    def normalize_neo_latin_1to1(cls, text: str) -> str:
        """Apply strict 1-to-1 length-preserving Neo-Latin orthographic normalization."""
        if not text:
            return ""

        res = _sanitize_control_and_escape_1to1(text)

        # Replace angle brackets immediately bounding Latin names (<Erasmo>, <VIVES ERASMO>) 1-to-1.
        res = cls._ANGLE_BOUNDED_WORD_RE.sub(lambda m: f" {m.group(1)} ", res)

        # 1. Convert all-caps words (e.g. ERASMVS, GVILHELMO, BVDAEO) right-to-left to Title Case.
        def _title_caps(match: re.Match[str]) -> str:
            word = match.group(0)
            if word in cls._LOWERCASE_ALL_CAPS:
                return word.lower().replace("v", "u")
            if cls._ROMAN_NUMERAL_RE.match(word):
                return word
            if word in {"SPD", "SD", "SP"}:
                return word
            out = [""] * len(word)
            for i in range(len(word) - 1, -1, -1):
                ch = word[i]
                if ch != "V":
                    out[i] = ch if i == 0 else ch.lower()
                else:
                    nxt = out[i + 1] if i + 1 < len(word) else ""
                    nxt_vow = bool(nxt) and nxt.lower() in "aeiouy"
                    prev = word[i - 1] if i > 0 else ""
                    if prev == "Q" or (prev in ("G", "S") and nxt_vow) or not nxt_vow:
                        out[i] = "U" if i == 0 else "u"
                    else:
                        out[i] = "V" if i == 0 else "v"
            return "".join(out)

        res = cls._ALL_CAPS_WORD_RE.sub(_title_caps, res)

        # 2. Convert word-initial v/V before consonants (vt -> ut, vnquam -> unquam).
        res = cls._INITIAL_VOCALIC_V_RE.sub(
            lambda m: ("U" if m.group(1) == "V" else "u") + m.group(2),
            res,
        )

        # 3. Convert intervocalic u -> v (Louanii -> Lovanii, Ouidius -> Ovidius) and r+u+vowel -> rv.
        res = cls._INTERVOCALIC_U_RE.sub("v", res)
        res = cls._POST_LIQUID_U_RE.sub("v", res)

        assert len(res) == len(text), "Latin 1-to-1 normalization altered text length."
        return res

    def prepare_text(self, text: str) -> str:
        """Normalize Neo-Latin all-caps headers and u/v orthography 1-to-1."""
        return self.normalize_neo_latin_1to1(text)

    def filter_span(self, text: str, span: NERSpan) -> bool:
        """Discard Roman numerals, epistolary abbreviations, and Latin function words."""
        mention = span.mention.strip()
        if len(mention) <= 1:
            return False

        # Reject Roman numeral dates and numbers (e.g. M.CCCC.XCIX, M.D.VIII, III).
        if self._ROMAN_NUMERAL_RE.match(mention.replace(" ", "")):
            return False

        norm_lower = re.sub(r"\s+", " ", mention.lower()).rstrip(".")
        if norm_lower in self._EPISTOLARY_NOISE or norm_lower in self._LATIN_STOP_SPANS:
            return False

        return True

    @classmethod
    def _normalize_token_to_nominative(cls, token: str, entity_type: str) -> str:
        """Conservatively normalize a single inflected Latin proper-noun token."""
        if not token or len(token) < 4:
            return token
        if token.endswith("."):
            return token

        low = token.lower()
        if low in cls._KEEP_FINAL_O:
            return token

        if entity_type == "PER":
            if low in cls._DATIVE_AE_TO_AS:
                return token[:-2] + "as"
            if low.endswith("ee") and len(token) >= 5:
                return token[:-1] + "us"
            if low.endswith("eo") and len(token) >= 5:
                return token[:-1] + "us"
            if low.endswith("io") and len(token) >= 6:
                return token[:-1] + "us"
            if low.endswith("o") and len(token) >= 4:
                return token[:-1] + "us"
            if low.endswith(("um", "o", "e")) and len(token) >= 5:
                if low.endswith("ium"):
                    return token[:-2] + "us"
                if low.endswith("o"):
                    return token[:-1] + "us"
                if low.endswith("um"):
                    return token[:-2] + "us"
                if low.endswith("e") and not low.endswith(("ae", "oe")):
                    return token[:-1] + "us"
            if low.endswith("i") and len(token) >= 6 and not low.endswith(("ii", "ei")):
                return token[:-1] + "us"
        elif entity_type == "LOC":
            # Common Latin place-name oblique endings (Luteciam -> Lutecia, Louanii -> Lovanium, Aureliae -> Aurelia).
            if low.endswith("am") and len(token) >= 5:
                return token[:-1]
            if low.endswith("ae") and len(token) >= 5:
                return token[:-1]
            if low.endswith("ii") and len(token) >= 6:
                return token[:-1] + "um"
            if low.endswith("is") and len(token) >= 6 and low.endswith("iis"):
                return token[:-2] + "um"

        return token

    def canonicalize(
        self,
        surface: str,
        entity_type: str,
        lemma: Optional[str] = None,
    ) -> Optional[str]:
        """Produce modernized, u/v-normalized Latin nominative forms for Wikidata candidate generation."""
        raw_base = lemma.strip() if (lemma and lemma.strip()) else surface.strip()
        if not raw_base:
            return None

        cleaned = Canonicalizer.normalize_historical_orthography(raw_base)
        cleaned = self.normalize_neo_latin_1to1(cleaned)

        # If a multi-word or single-word surface was all-caps, ensure Title Case.
        parts = cleaned.split()
        norm_parts: List[str] = []
        for idx, part in enumerate(parts):
            if part and part[0].islower() and (surface and surface[0].isupper()):
                part = part[0].upper() + part[1:]
            # Apply conservative nominative restoration across every token in PER, or final token otherwise.
            if not (lemma and lemma.strip()) and (entity_type == "PER" or idx == len(parts) - 1):
                part = self._normalize_token_to_nominative(part, entity_type)
            norm_parts.append(part)

        return " ".join(norm_parts)

    @classmethod
    def _is_nominative_name_token(cls, norm_tok: str) -> bool:
        """Return True if a normalized Latin token looks like a nominative personal name."""
        low = norm_tok.lower()
        if low in ("rot.", "m.", "c.", "l.", "p.", "q.", "t."):
            return True
        if low.endswith(("us", "er", "es", "as")):
            return True
        return False

    @classmethod
    def _is_dative_name_token(cls, norm_tok: str) -> bool:
        """Return True if a normalized Latin token looks like a dative recipient name."""
        low = norm_tok.lower()
        if low in cls._KEEP_FINAL_O:
            return False
        if low.endswith(("o", "ae")):
            return True
        return False

    def _split_sender_recipient_range(self, text: str, seg_start: int, seg_end: int) -> List[Tuple[int, int]]:
        """Split a Latin epistolary header span into (sender_range, recipient_range) if both exist."""
        sub = text[seg_start:seg_end]
        # Skip epistolary stop/pronoun words at edges.
        tok_matches = list(re.finditer(r"[A-Za-z]+(?:\.)?", sub))
        # Trim leading/trailing stop words (IDEM, EIDEM, SVO, S., D.).
        valid = [
            m for m in tok_matches
            if m.group(0).lower().rstrip(".") not in self._LATIN_STOP_SPANS
            and m.group(0).lower().rstrip(".") not in self._EPISTOLARY_NOISE
        ]
        if not valid:
            return []

        norm_toks = [self.normalize_neo_latin_1to1(m.group(0)) for m in valid]
        if len(valid) >= 2:
            # Find transition from nominative sender token(s) to dative recipient token(s).
            split_idx: Optional[int] = None
            for i in range(1, len(valid)):
                prev_norm = norm_toks[i - 1]
                cur_norm = norm_toks[i]
                next_norm = norm_toks[i + 1] if i + 1 < len(valid) else ""
                is_cur_dat_start = (
                    self._is_dative_name_token(cur_norm)
                    or (cur_norm.lower() in self._PRAENOMEN_INITIALS and self._is_dative_name_token(next_norm))
                )
                if self._is_nominative_name_token(prev_norm) and is_cur_dat_start:
                    split_idx = i
                    break
            if split_idx is not None:
                s1 = seg_start + valid[0].start()
                e1 = seg_start + valid[split_idx - 1].end()
                s2 = seg_start + valid[split_idx].start()
                e2 = seg_start + valid[-1].end()
                return [(s1, e1), (s2, e2)]

        # Also split across explicit <...> boundaries inside a header (e.g. "Paulus Bombasius <Erasmo>").
        if "<" in sub and ">" in sub:
            out_ranges: List[Tuple[int, int]] = []
            for part_m in re.finditer(r"[^<>]+", sub):
                p_toks = [
                    m for m in re.finditer(r"[A-Za-z]+(?:\.)?", part_m.group(0))
                    if m.group(0).lower().rstrip(".") not in self._LATIN_STOP_SPANS
                    and m.group(0).lower().rstrip(".") not in self._EPISTOLARY_NOISE
                ]
                if p_toks:
                    base_off = seg_start + part_m.start()
                    out_ranges.append((base_off + p_toks[0].start(), base_off + p_toks[-1].end()))
            if out_ranges:
                return out_ranges

        return [(seg_start + valid[0].start(), seg_start + valid[-1].end())]

    def postprocess_spans(
        self,
        text: str,
        spans: List[NERSpan],
        allowed_types: Set[str],
        source_model: str = "",
        min_confidence: float = 0.45,
    ) -> List[NERSpan]:
        """Split merged nominative+dative salutations and recover missed Neo-Latin header names."""
        if "PER" not in allowed_types or not text:
            return spans

        processed: List[NERSpan] = []
        for sp in spans:
            if sp.type == "PER" and len(sp.mention.split()) >= 2:
                parts_ranges = self._split_sender_recipient_range(text, sp.start_char, sp.end_char)
                if len(parts_ranges) > 1:
                    for rs, re_ in parts_ranges:
                        m_sub = text[rs:re_]
                        if m_sub:
                            processed.append(
                                NERSpan(
                                    mention=m_sub,
                                    canonical_name=Canonicalizer.build_canonical_name(m_sub, "PER", self.language_code, adapter=self),
                                    type="PER",
                                    start_char=rs,
                                    end_char=re_,
                                    confidence=sp.confidence,
                                    source_model=sp.source_model,
                                    raw_tag=sp.raw_tag,
                                )
                            )
                    continue
            processed.append(sp)

        # Inspect opening header window (up to first 180 chars) for missed epistolary salutations.
        head_limit = min(len(text), 180)
        head_slice = _sanitize_control_and_escape_1to1(text[:head_limit])
        header_ranges: List[Tuple[int, int]] = []
        for pat in (self._SALUTATION_HEADER_RE, self._ALL_CAPS_HEADER_DOT_RE):
            m = pat.search(head_slice)
            if m:
                header_ranges.extend(self._split_sender_recipient_range(text, m.start(1), m.end(1)))
                break

        for rs, re_ in header_ranges:
            m_sub = text[rs:re_].strip()
            if not m_sub:
                continue
            cs, ce, clean_sub = SpanHygiene.clean_span_boundary(text, rs, re_)
            if not clean_sub or ce <= cs:
                continue
            overlaps_existing = any(cs < sp.end_char and ce > sp.start_char for sp in processed)
            if not overlaps_existing:
                cand = NERSpan(
                    mention=clean_sub,
                    canonical_name=Canonicalizer.build_canonical_name(clean_sub, "PER", self.language_code, adapter=self),
                    type="PER",
                    start_char=cs,
                    end_char=ce,
                    confidence=max(min_confidence, 0.90),
                    source_model=f"{source_model}+la_header" if source_model else "la_header",
                    raw_tag="PER",
                )
                if self.filter_span(text, cand):
                    processed.append(cand)

        return SpanHygiene.deduplicate_overlapping_spans(processed)

    def llm_prompt_hint(self) -> str:
        """Return Latin-specific guidance for LLM fallback NER extraction."""
        return (
            "Latin text guidance: Handle Renaissance/Neo-Latin u/v and i/j orthography "
            "(e.g. 'Seruati', 'Louanii', 'ERASMVS'), all-caps epistolary salutations, and "
            "ignore Roman numeral dates (e.g. 'M.D.VIII') and abbreviations ('S. P. D.'). "
            "Set 'canonical_name' to the modernized nominative Latin form (e.g. 'Erasmus Roterodamus', 'Lovanium')."
        )


class LanguageAdapterRegistry:
    """Registry mapping ISO language codes to plug-and-play BaseLanguageAdapter instances."""

    def __init__(self, register_defaults: bool = True):
        """Initialize adapter registry with optional built-in language adapters."""
        self._adapters: Dict[str, BaseLanguageAdapter] = {}
        self._default_adapter = BaseLanguageAdapter()
        if register_defaults:
            self.register("la", LatinTextAdapter())
            greek_adapter = GreekLanguageAdapter()
            self.register("grc", greek_adapter)
            self.register("el", greek_adapter)

    def register(self, language: str, adapter: BaseLanguageAdapter) -> None:
        """Register or replace an adapter for an ISO language code."""
        self._adapters[(language or "").strip().lower()] = adapter

    def get(self, language: str) -> BaseLanguageAdapter:
        """Return the registered adapter for a language, or the default no-op adapter."""
        return self._adapters.get((language or "").strip().lower(), self._default_adapter)


_DEFAULT_ADAPTER_REGISTRY = LanguageAdapterRegistry(register_defaults=True)


def _unicode_script_family(ch: str) -> Optional[str]:
    """Return the normalized Unicode script family for an alphabetic character."""
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    if not name:
        return None
    family = name.split(" ", 1)[0]
    if family in ("CJK", "HIRAGANA", "KATAKANA", "BOPOMOFO"):
        return "CJK"
    return family


_SCRIPT_DEFAULT_LANG: Dict[str, str] = {
    "GREEK": "grc",
    "CYRILLIC": "ru",
    "ARABIC": "ar",
    "HEBREW": "he",
    "HANGUL": "ko",
    "CJK": "zh",
    "TAMIL": "ta",
    "DEVANAGARI": "hi",
    "BENGALI": "bn",
    "THAI": "th",
    "GEORGIAN": "ka",
    "ARMENIAN": "hy",
}

_LANG_TO_SCRIPT: Dict[str, str] = {
    "grc": "GREEK", "el": "GREEK",
    "ru": "CYRILLIC", "uk": "CYRILLIC", "bg": "CYRILLIC", "mk": "CYRILLIC", "sr": "CYRILLIC", "be": "CYRILLIC",
    "ar": "ARABIC", "fa": "ARABIC", "ur": "ARABIC", "ps": "ARABIC", "ku": "ARABIC", "sd": "ARABIC", "ug": "ARABIC",
    "he": "HEBREW", "yi": "HEBREW",
    "ko": "HANGUL",
    "zh": "CJK", "ja": "CJK",
    "ta": "TAMIL",
    "hi": "DEVANAGARI", "mr": "DEVANAGARI", "ne": "DEVANAGARI", "sa": "DEVANAGARI",
    "bn": "BENGALI",
    "th": "THAI",
    "ka": "GEORGIAN",
    "hy": "ARMENIAN",
}

_NEO_LATIN_MARKER_RE = re.compile(r"\b[A-Z]{2,}VS\b|\bS\.\s*(?:P\.\s*)?D\.")
_JAPANESE_KANA_RE = re.compile(r"[\u3040-\u30ff]")


def _is_lang_compatible_with_script(lang_code: str, script_fam: str) -> bool:
    """Return True if an ISO language code is written in the given Unicode script family."""
    code = (lang_code or "").strip().lower()
    if not code or code == "default":
        return script_fam == "LATIN"
    if code == "sr":
        return script_fam in ("CYRILLIC", "LATIN")
    expected_script = _LANG_TO_SCRIPT.get(code)
    if expected_script is not None:
        return expected_script == script_fam
    return script_fam == "LATIN"


def segment_multilingual_text(
    text: str,
    primary_lang: str,
    detector: Optional["LanguageDetector"] = None,
    min_secondary_chars: int = 6,
    min_lang_confidence: float = 0.85,
) -> List[Tuple[int, int, str, str]]:
    """Split a multilingual document into offset-preserving segments routed to each segment's native language."""
    if not text or not text.strip():
        return [(0, len(text), primary_lang, text)]

    # 1. Partition text into contiguous Unicode script runs, skipping CSI/escape single-char blips.
    runs: List[Tuple[int, int, str, int]] = []
    run_start: Optional[int] = None
    run_script: Optional[str] = None
    run_alpha_count = 0
    last_alpha_end = 0
    n_text = len(text)

    for idx, ch in enumerate(text):
        fam = _unicode_script_family(ch)
        if fam is None:
            continue
        # Ignore 1-char Latin escape suffix glued after digits/CSI delimiters (e.g. [107;5uΚΑΙ).
        if (
            fam == "LATIN"
            and idx > 0
            and (text[idx - 1].isdigit() or text[idx - 1] in ";[")
            and idx + 1 < n_text
            and _unicode_script_family(text[idx + 1]) not in (None, "LATIN")
        ):
            continue
        if run_start is None:
            run_start = idx
            run_script = fam
            run_alpha_count = 1
        elif fam == run_script:
            run_alpha_count += 1
        else:
            runs.append((run_start, last_alpha_end, run_script, run_alpha_count))
            run_start = idx
            run_script = fam
            run_alpha_count = 1
        last_alpha_end = idx + 1

    if run_start is not None and run_script is not None:
        runs.append((run_start, last_alpha_end, run_script, run_alpha_count))

    if not runs:
        return [(0, len(text), primary_lang, text)]

    # Expand first/last run to cover leading/trailing non-alphabetic characters.
    runs[0] = (0, runs[0][1], runs[0][2], runs[0][3])
    runs[-1] = (runs[-1][0], len(text), runs[-1][2], runs[-1][3])

    # Determine the script family of primary_lang (without hardcoding specific languages).
    script_counts: Dict[str, int] = {}
    for _, _, r_script, r_alpha in runs:
        script_counts[r_script] = script_counts.get(r_script, 0) + r_alpha
    dominant_script = max(script_counts.items(), key=lambda kv: kv[1])[0]
    primary_script = _LANG_TO_SCRIPT.get((primary_lang or "").strip().lower())
    if primary_script is None:
        primary_script = "LATIN" if "LATIN" in script_counts else dominant_script

    # Separate distinct multi-character script segments cleanly without swallowing headers/quotes.
    major_runs: List[Tuple[int, int, str, int]] = []
    pending_start: Optional[int] = None
    for idx, (rs, re_, r_script, r_alpha) in enumerate(runs):
        next_s = runs[idx + 1][0] if idx + 1 < len(runs) else len(text)
        seg_s = pending_start if pending_start is not None else rs
        min_thresh = min(min_secondary_chars, 4) if r_script != "CJK" else min(min_secondary_chars, 2)
        is_significant = (
            (r_script == primary_script)
            or (r_alpha >= min_secondary_chars)
            or (r_alpha >= min_thresh and (" " in text[rs:re_] or r_alpha >= 4 or r_script == "CJK"))
            or (len(runs) == 1)
        )
        if is_significant:
            major_runs.append((seg_s, next_s, r_script, r_alpha))
            pending_start = None
        else:
            if major_runs:
                prev_s, _, prev_script, prev_alpha = major_runs[-1]
                major_runs[-1] = (prev_s, next_s, prev_script, prev_alpha + r_alpha)
            else:
                pending_start = seg_s

    if pending_start is not None and not major_runs:
        major_runs = [(0, len(text), runs[0][2], sum(r[3] for r in runs))]

    # Pool text per script family so short same-script segments reinforce classification.
    pooled_by_script: Dict[str, str] = {}
    for ms, me, m_script, _ in major_runs:
        s_txt = text[ms:me].strip()
        if s_txt:
            pooled_by_script[m_script] = (pooled_by_script.get(m_script, "") + " " + s_txt).strip()

    script_base_lang: Dict[str, str] = {}

    def _classify_segment(seg_text: str, script_fam: str) -> str:
        # 1. Polytonic Greek always maps to 'grc' regardless of modern Greek detector bias.
        if script_fam == "GREEK" and GreekPolytonicAdapter.is_polytonic(seg_text):
            return "grc"

        # 2. Try statistical detection on the segment if long enough, enforcing script compatibility.
        if detector is not None and len(seg_text.strip()) >= 20:
            try:
                unforced = LanguageDetector(
                    forced_language=None,
                    backend=getattr(detector, "backend", "auto"),
                    low_accuracy_mode=getattr(detector, "low_accuracy_mode", True),
                )
                det_lang, det_conf = unforced.detect(seg_text)
                if det_lang and det_conf >= min_lang_confidence and _is_lang_compatible_with_script(det_lang, script_fam):
                    return det_lang
            except Exception:
                pass

        # 3. Try pooled script-family classification once if not yet cached.
        if script_fam not in script_base_lang and detector is not None:
            pool_txt = pooled_by_script.get(script_fam, "")
            if len(pool_txt) >= 20:
                try:
                    unforced = LanguageDetector(
                        forced_language=None,
                        backend=getattr(detector, "backend", "auto"),
                        low_accuracy_mode=getattr(detector, "low_accuracy_mode", True),
                    )
                    det_lang, det_conf = unforced.detect(pool_txt)
                    if det_lang and det_conf >= 0.70 and _is_lang_compatible_with_script(det_lang, script_fam):
                        script_base_lang[script_fam] = det_lang
                except Exception:
                    pass
        if script_fam in script_base_lang:
            return script_base_lang[script_fam]

        # 4. Fallback when detector is unavailable or low-confidence: map non-Latin scripts cleanly.
        if script_fam in _SCRIPT_DEFAULT_LANG:
            if script_fam == "GREEK":
                if primary_lang in ("grc", "el"):
                    return primary_lang
                return "grc" if GreekPolytonicAdapter.is_polytonic(pooled_by_script.get("GREEK", seg_text)) else "el"
            if script_fam == "CJK":
                if primary_lang in ("ja", "zh"):
                    return primary_lang
                pool_cjk = pooled_by_script.get("CJK", seg_text)
                return "ja" if _JAPANESE_KANA_RE.search(pool_cjk) else "zh"
            return _SCRIPT_DEFAULT_LANG[script_fam]

        # 5. Latin script: preserve primary_lang if compatible; otherwise detect Neo-Latin vs generic multilingual.
        if _is_lang_compatible_with_script(primary_lang, "LATIN") and primary_lang not in ("auto", ""):
            return primary_lang
        pool_lat = pooled_by_script.get("LATIN", seg_text)
        if primary_lang == "grc" or _NEO_LATIN_MARKER_RE.search(pool_lat):
            return "la"
        return "default"

    # 2. Build (start, end, lang) slices across script runs or same-script paragraphs.
    para_break_re = re.compile(r"[^\n\x0b\x0c\u2028\u2029]+[\n\x0b\x0c\u2028\u2029]*")
    raw_slices: List[Tuple[int, int, str]] = []
    if len(major_runs) > 1:
        for ms, me, m_script, _ in major_runs:
            seg_str = text[ms:me]
            if not seg_str.strip():
                continue
            if detector is not None and len(seg_str) >= 160 and any(sep in seg_str for sep in ("\n", "\x0b", "\x0c")):
                for pm in para_break_re.finditer(seg_str):
                    p_str = pm.group(0)
                    if p_str.strip():
                        raw_slices.append((ms + pm.start(), ms + pm.end(), _classify_segment(p_str, m_script)))
            else:
                raw_slices.append((ms, me, _classify_segment(seg_str, m_script)))
    else:
        sole_script = major_runs[0][2]
        if detector is not None and any(sep in text for sep in ("\n", "\x0b", "\x0c")):
            for pm in para_break_re.finditer(text):
                para = pm.group(0)
                if para.strip():
                    p_lang = _classify_segment(para, sole_script) if len(para.strip()) >= max(min_secondary_chars, 20) else primary_lang
                    raw_slices.append((pm.start(), pm.end(), p_lang))
        if not raw_slices:
            return [(0, len(text), _classify_segment(text, sole_script), text)]

    # 3. Coalesce adjacent slices that resolved to the same language.
    coalesced: List[Tuple[int, int, str, str]] = []
    for s, e, lang in raw_slices:
        if coalesced and coalesced[-1][2] == lang:
            prev_s, _, prev_lang, _ = coalesced[-1]
            coalesced[-1] = (prev_s, e, prev_lang, text[prev_s:e])
        else:
            coalesced.append((s, e, lang, text[s:e]))

    return coalesced or [(0, len(text), primary_lang, text)]


def segment_mixed_scripts(
    text: str,
    primary_lang: str,
    min_secondary_chars: int = 6,
) -> List[Tuple[int, int, str, str]]:
    """Backward-compatible wrapper around segment_multilingual_text."""
    return segment_multilingual_text(
        text=text,
        primary_lang=primary_lang,
        detector=None,
        min_secondary_chars=min_secondary_chars,
    )


# ---------------------------------------------------------------------------
# Canonicalizer and historical normalizer
# ---------------------------------------------------------------------------

class Canonicalizer:
    """Historical orthographic normalizer and canonical encyclopedic name generator."""

    # historical character replacements (long-s, rotunda, ligatures).
    _HISTORICAL_CHAR_MAP: Dict[str, str] = {
        "ſ": "s",  # long s common in 1500s-1800s printing
        "ꝛ": "r",  # r rotunda
        "æ": "ae",
        "œ": "oe",
        "Æ": "Ae",
        "Œ": "Oe",
    }

    @classmethod
    def normalize_historical_orthography(cls, text: str) -> str:
        """Normalize historical printing quirks into standard modern equivalents."""
        if not text:
            return ""
        # replace long-s and ligatures.
        res = text
        for k, v in cls._HISTORICAL_CHAR_MAP.items():
            res = res.replace(k, v)

        # normalize Fraktur combining umlaut e (e.g. a\u0364 -> ä).
        res = res.replace("a\u0364", "ä").replace("o\u0364", "ö").replace("u\u0364", "ü")
        res = res.replace("A\u0364", "Ä").replace("O\u0364", "Ö").replace("U\u0364", "Ü")

        # remove soft hyphens and line-break hyphens.
        res = res.replace("\xad", "").replace("-\n", "").replace("-\r\n", "")
        return res

    @classmethod
    def build_canonical_name(
        cls,
        surface: str,
        entity_type: str,
        language: str,
        lemma: Optional[str] = None,
        adapter: Optional[BaseLanguageAdapter] = None,
    ) -> str:
        """Derive standard nominative encyclopedic name from mention, optional lemma, and language adapter."""
        lang = (language or "en").lower()
        active_adapter = adapter or _DEFAULT_ADAPTER_REGISTRY.get(lang)
        adapted = active_adapter.canonicalize(surface=surface, entity_type=entity_type, lemma=lemma)
        if adapted:
            return adapted

        if lemma and lemma.strip():
            # if lemma is provided by LatinCy, spaCy, or Stanza, prioritize it.
            cleaned_lemma = cls.normalize_historical_orthography(lemma.strip())
            # restore capitalization if original was capitalized.
            if surface and surface[0].isupper() and cleaned_lemma and cleaned_lemma[0].islower():
                cleaned_lemma = cleaned_lemma[0].upper() + cleaned_lemma[1:]
            return cleaned_lemma

        cleaned = cls.normalize_historical_orthography(surface.strip())
        if not cleaned:
            return surface

        return cleaned


# ---------------------------------------------------------------------------
# Language detector
# ---------------------------------------------------------------------------

class LanguageDetector:
    """Module-backed language detector prioritizing py3langid with lightweight lingua fallback."""

    _TAG_RE = re.compile(r"<START(?:\s+[^>]*)?>|<END>", re.IGNORECASE)
    _URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
    _ISO3_TO_ISO1: Dict[str, str] = {
        "lat": "la",
        "grc": "grc",
        "ell": "el",
        "deu": "de",
        "eng": "en",
        "fra": "fr",
        "nld": "nl",
        "ita": "it",
        "spa": "es",
        "por": "pt",
        "pol": "pl",
        "rus": "ru",
        "ukr": "uk",
        "swe": "sv",
        "dan": "da",
        "nob": "nb",
        "nno": "nn",
        "cat": "ca",
        "ron": "ro",
        "hrv": "hr",
        "lit": "lt",
        "fin": "fi",
        "slv": "sl",
        "mkd": "mk",
        "jpn": "ja",
        "zho": "zh",
        "kor": "ko",
        "ara": "ar",
        "fas": "fa",
        "per": "fa",
        "srp": "sr",
        "tam": "ta",
        "tur": "tr",
        "heb": "he",
        "hin": "hi",
        "bul": "bg",
        "ces": "cs",
        "hun": "hu",
        "vie": "vi",
        "ind": "id",
        "gle": "ga",
    }
    _cached_py3langid_identifier: Any = None
    _cached_lingua_detectors: Dict[bool, Any] = {}

    def __init__(
        self,
        forced_language: Optional[str] = None,
        backend: str = "auto",
        low_accuracy_mode: bool = True,
    ):
        """Initialize language detector with optional manual override and backend preference."""
        self.forced_language = forced_language.strip().lower() if forced_language else None
        self.backend = (backend or "auto").strip().lower()
        self.low_accuracy_mode = bool(low_accuracy_mode)
        self.last_backend_used: str = ""

    @staticmethod
    def _prepare_sample(text: str) -> str:
        """Strip entity markup tags, CSI paste escapes, and URLs before classification."""
        cleaned = _sanitize_control_and_escape_1to1(text[:15000])
        cleaned = LanguageDetector._TAG_RE.sub(" ", cleaned)
        cleaned = LanguageDetector._URL_RE.sub(" ", cleaned)
        return " ".join(cleaned.split())

    @classmethod
    def _get_py3langid_identifier(cls) -> Any:
        """Return cached normalized-probability py3langid identifier."""
        if cls._cached_py3langid_identifier is None:
            if LanguageIdentifier is not None and PY3LANGID_MODEL_FILE is not None:
                cls._cached_py3langid_identifier = LanguageIdentifier.from_model_file(
                    PY3LANGID_MODEL_FILE,
                    norm_probs=True,
                )
            elif py3langid is not None:
                cls._cached_py3langid_identifier = py3langid
        return cls._cached_py3langid_identifier

    @classmethod
    def _get_lingua_detector(cls, low_accuracy_mode: bool = True) -> Any:
        """Return cached lightweight lingua language detector across all supported languages."""
        if low_accuracy_mode not in cls._cached_lingua_detectors:
            if LanguageDetectorBuilder is None:
                return None
            builder = LanguageDetectorBuilder.from_all_languages()
            if low_accuracy_mode and hasattr(builder, "with_low_accuracy_mode"):
                builder = builder.with_low_accuracy_mode()
            cls._cached_lingua_detectors[low_accuracy_mode] = builder.build()
        return cls._cached_lingua_detectors[low_accuracy_mode]

    def _detect_with_py3langid(self, sample: str) -> Optional[Tuple[str, float]]:
        """Run py3langid classification and return normalized (iso_code, confidence) if determined."""
        if not PY3LANGID_AVAILABLE:
            return None
        identifier = self._get_py3langid_identifier()
        if identifier is None:
            return None
        lang, score = identifier.classify(sample)
        code = (lang or "").strip().lower()
        if not code or code == "und":
            return None
        conf = float(score)
        if conf < 0.0 or conf > 1.0:
            # raw log-probabilities occur if a mock or older API omits norm_probs; clamp cleanly.
            conf = max(0.0, min(1.0, 1.0 / (1.0 + abs(conf) * 0.01)))
        return code, conf

    def _extract_lingua_iso_code(self, lingua_lang: Any) -> Optional[str]:
        """Convert a lingua Language enum value into a lowercase ISO language code."""
        if lingua_lang is None:
            return None
        iso1 = getattr(lingua_lang, "iso_code_639_1", None)
        if iso1 is not None and getattr(iso1, "name", None) and iso1.name.upper() != "NONE":
            return iso1.name.lower()
        iso3 = getattr(lingua_lang, "iso_code_639_3", None)
        if iso3 is not None and getattr(iso3, "name", None) and iso3.name.upper() != "NONE":
            raw_iso3 = iso3.name.lower()
            return self._ISO3_TO_ISO1.get(raw_iso3, raw_iso3)
        name = getattr(lingua_lang, "name", "")
        return name.lower()[:2] if name else None

    def _detect_with_lingua(self, sample: str) -> Optional[Tuple[str, float]]:
        """Run lingua classification in lightweight mode and return (iso_code, confidence)."""
        if not LINGUA_AVAILABLE:
            return None
        detector = self._get_lingua_detector(low_accuracy_mode=self.low_accuracy_mode)
        if detector is None:
            return None
        detected = detector.detect_language_of(sample)
        code = self._extract_lingua_iso_code(detected)
        if not code:
            return None

        confidence = 0.85
        if hasattr(detector, "compute_language_confidence_values"):
            try:
                conf_values = detector.compute_language_confidence_values(sample)
                if conf_values:
                    top_val = conf_values[0]
                    confidence = float(getattr(top_val, "value", confidence))
            except Exception:
                pass
        return code, max(0.0, min(1.0, confidence))

    def detect(self, text: str) -> Tuple[str, float]:
        """Identify ISO language code and confidence using py3langid first and lingua as fallback."""
        if self.forced_language and self.forced_language != "auto":
            self.last_backend_used = "forced"
            return self.forced_language, 1.0

        if not text or not text.strip():
            self.last_backend_used = "empty"
            return "en", 0.0

        sample = self._prepare_sample(text)
        if not sample:
            self.last_backend_used = "empty"
            return "en", 0.0

        if not PY3LANGID_AVAILABLE and not LINGUA_AVAILABLE:
            raise RuntimeError(
                "Language detection requires 'py3langid' or 'lingua-language-detector'. "
                "Install them with: pip install py3langid lingua-language-detector"
            )

        has_polytonic_greek = GreekPolytonicAdapter.is_polytonic(sample)
        cls_sample = GreekPolytonicAdapter.to_monotonic_accented_1to1(sample) if has_polytonic_greek else sample
        if _NEO_LATIN_MARKER_RE.search(cls_sample):
            cls_sample = LatinTextAdapter.normalize_neo_latin_1to1(cls_sample)

        def _finalize(res: Tuple[str, float]) -> Tuple[str, float]:
            code, conf = res
            if code == "el" and has_polytonic_greek:
                return "grc", conf
            return code, conf

        # prioritize py3langid over lingua unless backend explicitly requests lingua.
        if self.backend in ("auto", "py3langid") and PY3LANGID_AVAILABLE:
            try:
                res = self._detect_with_py3langid(cls_sample)
                if res is not None:
                    self.last_backend_used = "py3langid"
                    return _finalize(res)
            except Exception as err:
                logger.warning(f"py3langid language detection failed, trying lingua fallback: {err}")

        if self.backend in ("auto", "lingua", "py3langid") and LINGUA_AVAILABLE:
            try:
                res = self._detect_with_lingua(cls_sample)
                if res is not None:
                    self.last_backend_used = "lingua"
                    return _finalize(res)
            except Exception as err:
                logger.warning(f"lingua language detection failed: {err}")

        if self.backend == "lingua" and PY3LANGID_AVAILABLE:
            res = self._detect_with_py3langid(cls_sample)
            if res is not None:
                self.last_backend_used = "py3langid"
                return _finalize(res)

        raise RuntimeError(
            "Unable to classify document language using py3langid or lingua. "
            "Ensure 'py3langid' and 'lingua-language-detector' are installed correctly."
        )


# ---------------------------------------------------------------------------
# Type aligner
# ---------------------------------------------------------------------------

class TypeAligner:
    """Normalizes heterogeneous model entity labels into the project triple: PER, LOC, GRP."""

    # comprehensive mapping across CoNLL, OntoNotes, GLiNER, LatinCy, and HIPE schemas.
    _DEFAULT_MAPPING: Dict[str, str] = {
        # people (PER)
        "PER": "PER", "PERS": "PER", "PERSON": "PER", "INDIVIDUAL": "PER",
        "HISTORICAL_FIGURE": "PER", "HISTORICAL FIGURE": "PER", "MONARCH": "PER",
        "RULER": "PER", "AUTHOR": "PER", "PHILOSOPHER": "PER",
        "B-PER": "PER", "I-PER": "PER", "E-PER": "PER", "S-PER": "PER",
        "B-PERS": "PER", "I-PERS": "PER",
        "PRS": "PER", "B-PRS": "PER", "I-PRS": "PER",
        "B-PERSON": "PER", "I-PERSON": "PER",

        # places and locations (LOC)
        "LOC": "LOC", "LOCATION": "LOC", "GPE": "LOC", "PLACE": "LOC",
        "FAC": "LOC", "FACILITY": "LOC", "TOPO": "LOC", "GEOG": "LOC",
        "CITY": "LOC", "COUNTRY": "LOC", "REGION": "LOC", "RIVER": "LOC",
        "MOUNTAIN": "LOC", "BUILDING": "LOC", "ARCHAEOLOGICAL SITE": "LOC",
        "GEO": "LOC", "B-GEO": "LOC", "I-GEO": "LOC",
        "B-LOC": "LOC", "I-LOC": "LOC", "E-LOC": "LOC", "S-LOC": "LOC",
        "B-GPE": "LOC", "I-GPE": "LOC",
        "B-LOCATION": "LOC", "I-LOCATION": "LOC",
        "B-FAC": "LOC", "I-FAC": "LOC",

        # groups and organizations (GRP)
        "GRP": "GRP", "GROUP": "GRP", "ORG": "GRP", "ORGANIZATION": "GRP",
        "NORP": "GRP",  # nationalities or religious or political groups
        "CORP": "GRP", "CORPORATION": "GRP", "INSTITUTION": "GRP",
        "DYNASTY": "GRP", "TRIBE": "GRP", "FACTION": "GRP",
        "RELIGIOUS ORDER": "GRP", "MILITARY UNIT": "GRP", "POLITICAL GROUP": "GRP",
        "ETH": "GRP", "B-ETH": "GRP", "I-ETH": "GRP",
        "B-ORG": "GRP", "I-ORG": "GRP", "E-ORG": "GRP", "S-ORG": "GRP",
        "B-GRP": "GRP", "I-GRP": "GRP",
        "B-ORGANIZATION": "GRP", "I-ORGANIZATION": "GRP",
        "B-NORP": "GRP", "I-NORP": "GRP",
    }

    def __init__(
        self,
        custom_mapping: Optional[Dict[str, str]] = None,
        include_misc_demonyms: bool = False,
    ):
        """Initialize type aligner with default and optional custom tag mappings."""
        self.mapping = dict(self._DEFAULT_MAPPING)
        if custom_mapping:
            for k, v in custom_mapping.items():
                self.mapping[k.strip().upper()] = v.strip().upper()
        self.include_misc_demonyms = include_misc_demonyms

    def align_tag(self, raw_tag: str) -> Optional[str]:
        """Convert raw model tag to canonical PER, LOC, or GRP, or None if excluded."""
        if not raw_tag:
            return None
        cleaned = raw_tag.strip().upper()

        # check direct dictionary mapping.
        if cleaned in self.mapping:
            return self.mapping[cleaned]

        # check stripped BIO prefix.
        if cleaned.startswith(("B-", "I-", "E-", "S-")):
            base = cleaned[2:]
            if base in self.mapping:
                return self.mapping[base]

        # handle MISC if demonym option is explicitly requested.
        if self.include_misc_demonyms and "MISC" in cleaned:
            return "GRP"

        return None

    def register_mapping(self, source_tag: str, canonical_type: str) -> None:
        """Register or override a tag mapping rule to PER, LOC, or GRP."""
        target = canonical_type.strip().upper()
        if target not in ("PER", "LOC", "GRP"):
            raise ValueError(f"Target canonical type must be PER, LOC, or GRP, got: {canonical_type}")
        self.mapping[source_tag.strip().upper()] = target

    def load_schema_file(self, schema_path: Union[str, Path]) -> None:
        """Load external JSON schema defining custom entity mappings."""
        p = Path(schema_path)
        if not p.is_file():
            raise FileNotFoundError(f"Schema file not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, str):
                    self.register_mapping(k, v)


# ---------------------------------------------------------------------------
# Span hygiene and windowing utilities
# ---------------------------------------------------------------------------

class SpanHygiene:
    """Utilities for cleaning boundaries, merging particles, and deduplicating spans."""

    # noble, aristocratic, and locative particles to merge into name spans.
    _PARTICLES = {
        "von", "van", "van der", "van den", "van de", "von der", "von und zu", "vom", "zu", "zum", "zur",
        "de", "de'", "di", "d'", "du", "des", "da", "del", "della", "delle", "degli", "dei",
        "la", "le", "lo", "den", "der", "af", "av",
        "o'", "mac", "mc", "fitz",
    }

    @classmethod
    def clean_span_boundary(cls, text: str, start: int, end: int) -> Tuple[int, int, str]:
        """Trim surrounding punctuation or whitespace while keeping character offsets exact."""
        sub = text[start:end]
        if not sub:
            return start, end, ""

        orig_len = len(sub)
        l_stripped = sub.lstrip(" \t\n\r\x0b\x0c\"'([{<«“‘„,.;:-··")
        leading_cut = orig_len - len(l_stripped)

        r_stripped = l_stripped.rstrip(" \t\n\r\x0b\x0c\"')]}>»”’“!?:;,.-··")
        trailing_cut = len(l_stripped) - len(r_stripped)

        new_start = start + leading_cut
        new_end = end - trailing_cut

        final_slice = text[new_start:new_end]
        return new_start, new_end, final_slice

    @classmethod
    def heal_subword_clipping(cls, text: str, start: int, end: int) -> Tuple[int, int]:
        """Expand mid-word subword boundaries to whole alphabetic word boundaries for non-CJK scripts."""
        n = len(text)
        if start < 0 or end > n or end <= start:
            return start, end
        if text[start].isalpha():
            fam = _unicode_script_family(text[start])
            if fam not in (None, "CJK", "THAI"):
                while start > 0 and text[start - 1].isalpha() and _unicode_script_family(text[start - 1]) == fam:
                    start -= 1
        if text[end - 1].isalpha():
            fam_end = _unicode_script_family(text[end - 1])
            if fam_end not in (None, "CJK", "THAI"):
                while end < n and text[end].isalpha() and _unicode_script_family(text[end]) == fam_end:
                    end += 1
        return start, end

    @classmethod
    def merge_adjacent_particles(
        cls,
        text: str,
        spans: List[NERSpan],
        language: str = "en",
        adapter: Optional[BaseLanguageAdapter] = None,
    ) -> List[NERSpan]:
        """Merge adjacent same-type person spans separated only by noble or locative particles."""
        if len(spans) < 2:
            return spans

        spans_sorted = sorted(spans, key=lambda s: s.start_char)
        merged: List[NERSpan] = []
        i = 0

        while i < len(spans_sorted):
            cur = spans_sorted[i]
            while i + 1 < len(spans_sorted) and cur.type == "PER" and spans_sorted[i + 1].type == "PER":
                next_span = spans_sorted[i + 1]
                gap = text[cur.end_char:next_span.start_char].strip().lower().replace("’", "'").replace("`", "'")
                if gap in cls._PARTICLES or gap == "-\n":
                    # merge spans across particle or line-break hyphen.
                    new_end = next_span.end_char
                    new_mention = text[cur.start_char:new_end]
                    merged_canon = Canonicalizer.build_canonical_name(
                        new_mention,
                        "PER",
                        language,
                        adapter=adapter,
                    )
                    cur = NERSpan(
                        mention=new_mention,
                        canonical_name=merged_canon,
                        type="PER",
                        start_char=cur.start_char,
                        end_char=new_end,
                        confidence=min(cur.confidence, next_span.confidence),
                        source_model=cur.source_model,
                        raw_tag=cur.raw_tag,
                    )
                    i += 1  # consume next span
                else:
                    break
            merged.append(cur)
            i += 1

        return merged

    @classmethod
    def deduplicate_overlapping_spans(cls, spans: List[NERSpan]) -> List[NERSpan]:
        """Deduplicate overlapping spans, preferring longer coverage and higher confidence."""
        if not spans:
            return []

        # sort primarily by start position, then descending length, then descending confidence.
        sorted_spans = sorted(
            spans,
            key=lambda x: (x.start_char, -(x.end_char - x.start_char), -x.confidence),
        )

        unique_spans: List[NERSpan] = []
        claimed: List[Tuple[int, int]] = []

        for span in sorted_spans:
            s = span.start_char
            e = span.end_char
            if e <= s:
                continue
            # check intersection with previously claimed character ranges.
            if not any(s < ce and e > cs for cs, ce in claimed):
                claimed.append((s, e))
                unique_spans.append(span)

        unique_spans.sort(key=lambda x: x.start_char)
        return unique_spans


def chunk_text_micro(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> List[Tuple[int, int, str]]:
    """Partition text into small windows suitable for 512-token encoder models."""
    if len(text) <= chunk_size:
        return [(0, len(text), text)]

    chunks: List[Tuple[int, int, str]] = []
    start = 0
    total = len(text)

    while start < total:
        end = min(total, start + chunk_size)
        if end < total:
            # find natural break on paragraph, period, or space.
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
        if end >= total:
            break
        start = max(start + 1, end - overlap)

    return chunks


# ---------------------------------------------------------------------------
# Base backend and specialized model backends
# ---------------------------------------------------------------------------

class BaseNERBackend:
    """Abstract base class for all named entity recognition backends."""

    def __init__(
        self,
        backend_id: str,
        offline_mode: bool = False,
        target_device: Optional[Union[int, str]] = None,
        adapter_registry: Optional[LanguageAdapterRegistry] = None,
    ):
        """Initialize backend identifier, offline flag, target GPU device, and language adapters."""
        self.backend_id = backend_id
        self.offline_mode = offline_mode
        self.target_device = target_device
        self.adapter_registry = adapter_registry or _DEFAULT_ADAPTER_REGISTRY
        self.is_loaded = False

    def get_adapter(self, language: str) -> BaseLanguageAdapter:
        """Return the active language adapter for the given ISO language code."""
        reg = getattr(self, "adapter_registry", None) or _DEFAULT_ADAPTER_REGISTRY
        return reg.get(language)

    def load(self) -> None:
        """Load model weights and pipelines into memory."""
        self.is_loaded = True

    def unload(self) -> None:
        """Offload model weights and clear GPU memory."""
        self.is_loaded = False
        if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "release_gpu_memory"):
            gpu_manager.release_gpu_memory()
        else:
            gc.collect()
            if TORCH_AVAILABLE and torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def extract(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        min_confidence: float = 0.45,
        language: str = "en",
    ) -> List[NERSpan]:
        """Extract entity spans from text."""
        raise NotImplementedError


class SpacyNERBackend(BaseNERBackend):
    """NER backend powered by an installed spaCy pipeline package for any supported language."""

    def __init__(
        self,
        model_name: str = "en_core_web_sm",
        aligner: Optional[TypeAligner] = None,
        offline_mode: bool = False,
        target_device: Optional[Union[int, str]] = None,
        fallback_model_name: Optional[str] = None,
        backend_id: Optional[str] = None,
        default_language: str = "en",
    ):
        """Initialize spaCy NER backend with optional fallback package name."""
        super().__init__(backend_id=backend_id or f"spacy:{model_name}", offline_mode=offline_mode, target_device=target_device)
        self.model_name = model_name
        self.fallback_model_name = fallback_model_name
        self.default_language = default_language
        self.aligner = aligner or TypeAligner()
        self.nlp = None

    def load(self) -> None:
        """Load configured spaCy pipeline into memory."""
        if not SPACY_AVAILABLE:
            raise ImportError("spacy is required to load spaCy NER models.")
        logger.info(f"Loading spaCy NER model: {self.model_name}")
        try:
            self.nlp = spacy.load(self.model_name)
        except Exception as err:
            if self.fallback_model_name and self.fallback_model_name != self.model_name:
                logger.warning(f"Could not load spaCy model '{self.model_name}': {err}. Trying '{self.fallback_model_name}'.")
                self.nlp = spacy.load(self.fallback_model_name)
            else:
                raise
        self.is_loaded = True

    def unload(self) -> None:
        """Unload spaCy pipeline from memory."""
        self.nlp = None
        super().unload()

    def extract(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        min_confidence: float = 0.45,
        language: str = "en",
    ) -> List[NERSpan]:
        """Extract entity spans preserving native character offsets and lemmas."""
        if not self.nlp:
            self.load()

        allowed = {t.upper() for t in entity_types} if entity_types else {"PER", "LOC", "GRP"}
        effective_lang = language or self.default_language
        adapter = self.get_adapter(effective_lang)
        feed_text = adapter.prepare_text(text)
        spans: List[NERSpan] = []

        doc = self.nlp(feed_text)
        for ent in doc.ents:
            aligned_type = self.aligner.align_tag(ent.label_)
            if not aligned_type or aligned_type not in allowed:
                continue

            clean_start, clean_end, clean_sub = SpanHygiene.clean_span_boundary(text, ent.start_char, ent.end_char)
            if not clean_sub:
                continue

            canonical = Canonicalizer.build_canonical_name(
                surface=clean_sub,
                entity_type=aligned_type,
                language=effective_lang,
                lemma=ent.lemma_,
                adapter=adapter,
            )

            candidate = NERSpan(
                mention=clean_sub,
                canonical_name=canonical,
                type=aligned_type,
                start_char=clean_start,
                end_char=clean_end,
                confidence=1.0,
                source_model=self.backend_id,
                raw_tag=ent.label_,
            )
            if adapter.filter_span(text, candidate):
                spans.append(candidate)

        merged = SpanHygiene.merge_adjacent_particles(text, spans, language=effective_lang, adapter=adapter)
        deduped = SpanHygiene.deduplicate_overlapping_spans(merged)
        return adapter.postprocess_spans(
            text=text,
            spans=deduped,
            allowed_types=allowed,
            source_model=self.backend_id,
            min_confidence=min_confidence,
        )


class LatinCyBackend(SpacyNERBackend):
    """NER backend powered by LatinCy (la_core_web_lg / la_core_web_sm / trf)."""

    def __init__(
        self,
        model_name: str = "la_core_web_lg",
        aligner: Optional[TypeAligner] = None,
        offline_mode: bool = False,
        target_device: Optional[Union[int, str]] = None,
    ):
        """Initialize LatinCy backend with automatic small-model fallback."""
        super().__init__(
            model_name=model_name,
            aligner=aligner,
            offline_mode=offline_mode,
            target_device=target_device,
            fallback_model_name="la_core_web_sm",
            backend_id=f"latincy:{model_name}",
            default_language="la",
        )


class _LatinSubwordTokenizer:
    """Pure-Python subword tokenizer compatible with latin-bert (latin.subword.encoder + vocab.txt)."""

    _WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def __init__(self, encoder_path: Union[str, Path], vocab_path: Optional[Union[str, Path]] = None):
        """Load subword vocabulary from latin.subword.encoder and optional BERT vocab.txt."""
        self.encoder_path = self._resolve_encoder_file(Path(encoder_path))
        self.subwords: List[str] = []
        self.subword_set: Set[str] = set()
        self.subword_to_id: Dict[str, int] = {}

        with open(self.encoder_path, "r", encoding="utf-8") as f:
            for idx, raw_line in enumerate(f):
                line = raw_line.rstrip("\r\n")
                if len(line) >= 2 and line.startswith("'") and line.endswith("'"):
                    tok = line[1:-1]
                else:
                    tok = line
                self.subwords.append(tok)
                self.subword_set.add(tok)
                self.subword_to_id[tok] = idx

        self.vocab: Dict[str, int] = {}
        resolved_vocab = self._resolve_vocab_file(self.encoder_path, vocab_path)
        if resolved_vocab is not None and resolved_vocab.is_file():
            with open(resolved_vocab, "r", encoding="utf-8") as vf:
                for idx, raw_line in enumerate(vf):
                    self.vocab[raw_line.rstrip("\r\n")] = idx
        else:
            # Build fallback token-to-id map directly from the subword encoder.
            self.vocab = dict(self.subword_to_id)

        self.pad_id = self.vocab.get("[PAD]", self.vocab.get("<pad>", 0))
        self.unk_id = self.vocab.get("[UNK]", self.vocab.get("<EOS>", 1))
        self.cls_id = self.vocab.get("[CLS]", self.unk_id)
        self.sep_id = self.vocab.get("[SEP]", self.unk_id)
        self._has_uppercase = any(
            any(ch.isupper() for ch in tok)
            for tok in self.subwords
            if not tok.startswith(("<", "["))
        )

    @staticmethod
    def _resolve_encoder_file(path: Path) -> Path:
        """Locate latin.subword.encoder from a file path or latin-bert model directory."""
        if path.is_file():
            return path
        candidates = [
            path / "latin.subword.encoder",
            path / "models" / "subword_tokenizer_latin" / "latin.subword.encoder",
            path.parent / "subword_tokenizer_latin" / "latin.subword.encoder",
            path.parent.parent / "subword_tokenizer_latin" / "latin.subword.encoder",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Could not locate latin.subword.encoder from path: {path}")

    @staticmethod
    def _resolve_vocab_file(encoder_file: Path, vocab_path: Optional[Union[str, Path]]) -> Optional[Path]:
        """Locate optional BERT vocab.txt near the model or tokenizer directory."""
        candidates: List[Path] = []
        if vocab_path is not None:
            vp = Path(vocab_path)
            candidates.extend([vp, vp / "vocab.txt", vp.parent / "vocab.txt"])
        candidates.extend([
            encoder_file.parent / "vocab.txt",
            encoder_file.parent.parent / "latin_bert" / "vocab.txt",
        ])
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def encode_word(self, word: str) -> List[int]:
        """Split a single word into subword pieces using greedy longest-match and map to token IDs."""
        if not word:
            return []
        norm_word = word if self._has_uppercase else word.lower().replace("v", "u").replace("j", "i")
        target = norm_word + "_"
        pieces: List[str] = []
        pos = 0
        n = len(target)
        while pos < n:
            matched: Optional[str] = None
            for end in range(n, pos, -1):
                cand = target[pos:end]
                if cand in self.subword_set:
                    matched = cand
                    pos = end
                    break
            if matched is None:
                # Fall back to single character or UNK when unseen Unicode appears.
                pieces.append(target[pos])
                pos += 1
            else:
                pieces.append(matched)

        ids: List[int] = []
        for p in pieces:
            if p in self.vocab:
                ids.append(self.vocab[p])
            elif p.rstrip("_") in self.vocab:
                ids.append(self.vocab[p.rstrip("_")])
            else:
                ids.append(self.unk_id)
        return ids or [self.unk_id]

    def tokenize_with_offsets(self, text: str) -> List[Tuple[str, int, int, List[int]]]:
        """Return [(word_str, start_char, end_char, subword_ids), ...] preserving exact offsets."""
        out: List[Tuple[str, int, int, List[int]]] = []
        for m in self._WORD_RE.finditer(text):
            w = m.group(0)
            out.append((w, m.start(), m.end(), self.encode_word(w)))
        return out


class LatinBertNERBackend(BaseNERBackend):
    """NER backend for fine-tuned LatinBERT (RANLP) models using the custom latin.subword.encoder."""

    def __init__(
        self,
        model_name_or_path: str,
        tokenizer_path: Optional[str] = None,
        aligner: Optional[TypeAligner] = None,
        offline_mode: bool = False,
        target_device: Optional[Union[int, str]] = None,
    ):
        """Initialize LatinBERT NER backend with model checkpoint and custom subword encoder path."""
        super().__init__(
            backend_id=f"latin_bert:{model_name_or_path}",
            offline_mode=offline_mode,
            target_device=target_device,
        )
        self.model_name_or_path = model_name_or_path
        self.tokenizer_path = tokenizer_path or model_name_or_path
        self.aligner = aligner or TypeAligner()
        self.tokenizer: Optional[_LatinSubwordTokenizer] = None
        self.model = None
        self.device_str = "cpu"

    def load(self) -> None:
        """Load custom Latin subword tokenizer and token-classification model."""
        if not TRANSFORMERS_AVAILABLE or not TORCH_AVAILABLE:
            raise ImportError("torch and transformers are required for LatinBertNERBackend.")

        logger.info(f"Loading LatinBERT NER model: {self.model_name_or_path}")
        self.tokenizer = _LatinSubwordTokenizer(
            encoder_path=self.tokenizer_path,
            vocab_path=self.model_name_or_path,
        )

        load_kwargs: Dict[str, Any] = {}
        if self.offline_mode or os.environ.get("HF_HUB_OFFLINE") == "1":
            load_kwargs["local_files_only"] = True

        try:
            self.model = AutoModelForTokenClassification.from_pretrained(self.model_name_or_path, **load_kwargs)
        except Exception:
            self.model = AutoModelForTokenClassification.from_pretrained(self.model_name_or_path, local_files_only=True)

        if torch.cuda.is_available():
            if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_primary_device_str"):
                self.device_str = gpu_manager.get_primary_device_str()
            elif getattr(self, "target_device", None) is not None:
                self.device_str = f"cuda:{self.target_device}" if isinstance(self.target_device, int) else str(self.target_device)
            else:
                self.device_str = "cuda"
        else:
            self.device_str = "cpu"

        self.model.to(self.device_str)
        self.model.eval()
        self.is_loaded = True

    def unload(self) -> None:
        """Unload LatinBERT model and release GPU memory."""
        if self.model is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
        self.model = None
        self.tokenizer = None
        super().unload()

    def extract(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        min_confidence: float = 0.45,
        language: str = "la",
    ) -> List[NERSpan]:
        """Extract entity spans using custom subword tokenization and word-level BIO aggregation."""
        if self.model is None or self.tokenizer is None:
            self.load()

        allowed = {t.upper() for t in entity_types} if entity_types else {"PER", "LOC", "GRP"}
        adapter = self.get_adapter(language)
        feed_text = adapter.prepare_text(text)

        word_items = self.tokenizer.tokenize_with_offsets(feed_text)
        if not word_items:
            return []

        # Build <= 512-token windows preserving word boundaries.
        windows: List[List[Tuple[str, int, int, List[int]]]] = []
        cur_win: List[Tuple[str, int, int, List[int]]] = []
        cur_len = 2  # [CLS] and [SEP]
        for item in word_items:
            sub_len = len(item[3])
            if cur_win and cur_len + sub_len > 512:
                windows.append(cur_win)
                cur_win = [item]
                cur_len = 2 + sub_len
            else:
                cur_win.append(item)
                cur_len += sub_len
        if cur_win:
            windows.append(cur_win)

        id2label = getattr(self.model.config, "id2label", {}) or {}
        word_preds: List[Tuple[int, int, str, float]] = []

        with torch.no_grad():
            for win in windows:
                input_ids = [self.tokenizer.cls_id]
                first_sub_pos: List[int] = []
                for _, _, _, sub_ids in win:
                    first_sub_pos.append(len(input_ids))
                    input_ids.extend(sub_ids)
                input_ids.append(self.tokenizer.sep_id)

                if len(input_ids) > 512:
                    input_ids = input_ids[:512]

                inp_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device_str)
                attn_mask = torch.ones_like(inp_tensor)
                outputs = self.model(input_ids=inp_tensor, attention_mask=attn_mask)
                probs = torch.softmax(outputs.logits[0], dim=-1)

                for (_, w_start, w_end, _), tok_idx in zip(win, first_sub_pos):
                    if tok_idx >= probs.shape[0]:
                        continue
                    pred_id = int(torch.argmax(probs[tok_idx]).item())
                    conf = float(probs[tok_idx, pred_id].item())
                    raw_lbl = str(id2label.get(pred_id, id2label.get(str(pred_id), "O")))
                    word_preds.append((w_start, w_end, raw_lbl, conf))

        # Aggregate BIO word predictions into entity spans.
        raw_spans: List[NERSpan] = []
        cur_start: Optional[int] = None
        cur_end: Optional[int] = None
        cur_type: Optional[str] = None
        cur_raw_tag: str = ""
        cur_confs: List[float] = []

        def _flush_entity() -> None:
            if cur_start is None or cur_end is None or cur_type is None:
                return
            avg_conf = sum(cur_confs) / len(cur_confs) if cur_confs else 1.0
            if avg_conf < min_confidence or cur_type not in allowed:
                return
            clean_s, clean_e, clean_mention = SpanHygiene.clean_span_boundary(text, cur_start, cur_end)
            if not clean_mention:
                return
            canonical = Canonicalizer.build_canonical_name(clean_mention, cur_type, language, adapter=adapter)
            candidate = NERSpan(
                mention=clean_mention,
                canonical_name=canonical,
                type=cur_type,
                start_char=clean_s,
                end_char=clean_e,
                confidence=avg_conf,
                source_model=self.backend_id,
                raw_tag=cur_raw_tag,
            )
            if adapter.filter_span(text, candidate):
                raw_spans.append(candidate)

        for w_start, w_end, raw_lbl, conf in word_preds:
            aligned = self.aligner.align_tag(raw_lbl)
            upper_lbl = raw_lbl.strip().upper()
            if not aligned:
                _flush_entity()
                cur_start = cur_end = cur_type = None
                cur_confs = []
                continue

            is_begin = upper_lbl.startswith(("B-", "S-")) or cur_type != aligned
            if is_begin:
                _flush_entity()
                cur_start = w_start
                cur_end = w_end
                cur_type = aligned
                cur_raw_tag = raw_lbl
                cur_confs = [conf]
            else:
                cur_end = w_end
                cur_confs.append(conf)

        _flush_entity()
        merged = SpanHygiene.merge_adjacent_particles(text, raw_spans, language=language, adapter=adapter)
        deduped = SpanHygiene.deduplicate_overlapping_spans(merged)
        return adapter.postprocess_spans(
            text=text,
            spans=deduped,
            allowed_types=allowed,
            source_model=self.backend_id,
            min_confidence=min_confidence,
        )


class GLiNERBackend(BaseNERBackend):
    """Zero-shot and multilingual named entity recognition using GLiNER."""

    # Concise query labels avoid splitting probability mass across synonymous descriptors.
    _QUERY_LABEL_MAP: Dict[str, str] = {
        "person": "PER",
        "location": "LOC",
        "organization": "GRP",
        "group": "GRP",
    }

    # rich domain label descriptors passed into GLiNER / TypeAligner.
    _LABEL_MAP: Dict[str, str] = {
        "person": "PER",
        "historical figure": "PER",
        "monarch": "PER",
        "location": "LOC",
        "city": "LOC",
        "country": "LOC",
        "region": "LOC",
        "river": "LOC",
        "building": "LOC",
        "organization": "GRP",
        "group": "GRP",
        "political group": "GRP",
        "dynasty": "GRP",
        "religious order": "GRP",
        "tribe": "GRP",
        "military unit": "GRP",
    }

    def __init__(
        self,
        model_name_or_path: str = "urchade/gliner_multi-v2.1",
        aligner: Optional[TypeAligner] = None,
        offline_mode: bool = False,
        target_device: Optional[Union[int, str]] = None,
    ):
        """Initialize GLiNER backend."""
        super().__init__(backend_id=f"gliner:{model_name_or_path}", offline_mode=offline_mode, target_device=target_device)
        self.model_name_or_path = model_name_or_path
        self.aligner = aligner or TypeAligner()
        self.model = None

    def load(self) -> None:
        """Load GLiNER checkpoint honoring local directory and offline flags."""
        if not GLINER_AVAILABLE:
            raise ImportError("gliner is required to load GLiNERBackend.")
        logger.info(f"Loading GLiNER model: {self.model_name_or_path}")

        load_kwargs: Dict[str, Any] = {}
        if self.offline_mode or os.environ.get("HF_HUB_OFFLINE") == "1":
            load_kwargs["local_files_only"] = True

        try:
            self.model = GLiNER.from_pretrained(self.model_name_or_path, **load_kwargs)
        except Exception:
            # retry with local files only if online fetch fails.
            self.model = GLiNER.from_pretrained(self.model_name_or_path, local_files_only=True)

        if TORCH_AVAILABLE and torch.cuda.is_available():
            target_dev = "cuda"
            if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_primary_device_str"):
                target_dev = gpu_manager.get_primary_device_str()
            elif getattr(self, "target_device", None) is not None:
                target_dev = f"cuda:{self.target_device}" if isinstance(self.target_device, int) else str(self.target_device)
            self.model.to(target_dev)
        self.is_loaded = True

    def unload(self) -> None:
        """Unload GLiNER model from memory."""
        if self.model is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
        self.model = None
        super().unload()

    def extract(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        min_confidence: float = 0.45,
        language: str = "en",
    ) -> List[NERSpan]:
        """Extract entity spans using micro-chunking and native GLiNER offsets."""
        if not self.model:
            self.load()

        allowed = {t.upper() for t in entity_types} if entity_types else {"PER", "LOC", "GRP"}
        active_labels = [label for label, target in self._QUERY_LABEL_MAP.items() if target in allowed]
        adapter = self.get_adapter(language)
        if language in ("grc", "el"):
            feed_text = GreekPolytonicAdapter.to_monotonic_accented_1to1(_sanitize_control_and_escape_1to1(text))
        else:
            feed_text = adapter.prepare_text(text)

        # micro-chunk text to stay well under 384 tokens.
        chunks = chunk_text_micro(feed_text, chunk_size=1100, overlap=150)
        raw_spans: List[NERSpan] = []

        for c_start, c_end, chunk_str in chunks:
            try:
                preds = self.model.predict_entities(chunk_str, active_labels, threshold=min_confidence)
            except Exception as err:
                logger.warning(f"GLiNER prediction error on chunk: {err}")
                continue

            for p in preds:
                lbl = p.get("label", "")
                conf = float(p.get("score", 1.0))
                if conf < min_confidence:
                    continue

                aligned_type = self._LABEL_MAP.get(lbl) or self.aligner.align_tag(lbl)
                if not aligned_type or aligned_type not in allowed:
                    continue

                loc_s = int(p["start"])
                loc_e = int(p["end"])
                abs_s = c_start + loc_s
                abs_e = c_start + loc_e

                clean_s, clean_e, clean_mention = SpanHygiene.clean_span_boundary(text, abs_s, abs_e)
                if not clean_mention:
                    continue

                canonical = Canonicalizer.build_canonical_name(clean_mention, aligned_type, language, adapter=adapter)

                candidate = NERSpan(
                    mention=clean_mention,
                    canonical_name=canonical,
                    type=aligned_type,
                    start_char=clean_s,
                    end_char=clean_e,
                    confidence=conf,
                    source_model=self.backend_id,
                    raw_tag=lbl,
                )
                if adapter.filter_span(text, candidate):
                    raw_spans.append(candidate)

        merged = SpanHygiene.merge_adjacent_particles(text, raw_spans, language=language, adapter=adapter)
        deduped = SpanHygiene.deduplicate_overlapping_spans(merged)
        return adapter.postprocess_spans(
            text=text,
            spans=deduped,
            allowed_types=allowed,
            source_model=self.backend_id,
            min_confidence=min_confidence,
        )


class TransformerNERBackend(BaseNERBackend):
    """Hugging Face token-classification pipeline for historical and modern European NER."""

    def __init__(
        self,
        model_name_or_path: str,
        aligner: Optional[TypeAligner] = None,
        offline_mode: bool = False,
        target_device: Optional[Union[int, str]] = None,
    ):
        """Initialize Hugging Face token-classification backend."""
        super().__init__(backend_id=f"hf:{model_name_or_path}", offline_mode=offline_mode, target_device=target_device)
        self.model_name_or_path = model_name_or_path
        self.aligner = aligner or TypeAligner()
        self.pipe = None

    def load(self) -> None:
        """Load Hugging Face NER pipeline with aggregation_strategy='simple'."""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers is required for TransformerNERBackend.")
        logger.info(f"Loading transformer NER pipeline: {self.model_name_or_path}")

        device_idx = -1
        if TORCH_AVAILABLE and torch.cuda.is_available():
            if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_primary_gpu"):
                device_idx = gpu_manager.get_primary_gpu()
            elif getattr(self, "target_device", None) is not None and isinstance(self.target_device, int):
                device_idx = self.target_device
            else:
                device_idx = torch.cuda.current_device()
        load_kwargs: Dict[str, Any] = {}
        if self.offline_mode or os.environ.get("HF_HUB_OFFLINE") == "1":
            load_kwargs["local_files_only"] = True

        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, **load_kwargs)
            model = AutoModelForTokenClassification.from_pretrained(self.model_name_or_path, **load_kwargs)
            agg_strategy = "first" if getattr(tokenizer, "is_fast", False) else "simple"
            self.pipe = pipeline(
                "token-classification",
                model=model,
                tokenizer=tokenizer,
                aggregation_strategy=agg_strategy,
                device=device_idx,
            )
        except Exception:
            # retry with local files only if online lookup fails.
            tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, local_files_only=True)
            model = AutoModelForTokenClassification.from_pretrained(self.model_name_or_path, local_files_only=True)
            agg_strategy = "first" if getattr(tokenizer, "is_fast", False) else "simple"
            self.pipe = pipeline(
                "token-classification",
                model=model,
                tokenizer=tokenizer,
                aggregation_strategy=agg_strategy,
                device=device_idx,
            )

        self.is_loaded = True

    def unload(self) -> None:
        """Unload transformer pipeline and clear CUDA memory."""
        if self.pipe is not None and hasattr(self.pipe, "model") and self.pipe.model is not None:
            try:
                self.pipe.model.to("cpu")
            except Exception:
                pass
        self.pipe = None
        super().unload()

    def extract(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        min_confidence: float = 0.45,
        language: str = "en",
    ) -> List[NERSpan]:
        """Extract entity mentions across micro-chunks using native character offsets."""
        if not self.pipe:
            self.load()

        allowed = {t.upper() for t in entity_types} if entity_types else {"PER", "LOC", "GRP"}

        adapter = self.get_adapter(language)
        if language in ("grc", "el") and "uncased" not in self.model_name_or_path.lower():
            feed_text = GreekPolytonicAdapter.to_monotonic_accented_1to1(_sanitize_control_and_escape_1to1(text))
        else:
            feed_text = adapter.prepare_text(text)

        chunks = chunk_text_micro(feed_text, chunk_size=1200, overlap=150)
        raw_spans: List[NERSpan] = []

        for c_start, c_end, chunk_str in chunks:
            try:
                preds = self.pipe(chunk_str)
            except Exception as err:
                logger.warning(f"Transformer NER error on chunk: {err}")
                continue

            for p in preds:
                entity_group = p.get("entity_group") or p.get("entity") or ""
                conf = float(p.get("score", 1.0))
                if conf < min_confidence:
                    continue

                aligned_type = self.aligner.align_tag(entity_group)
                if not aligned_type or aligned_type not in allowed:
                    continue

                abs_s = c_start + int(p["start"])
                abs_e = c_start + int(p["end"])
                abs_s, abs_e = SpanHygiene.heal_subword_clipping(text, abs_s, abs_e)

                clean_s, clean_e, clean_mention = SpanHygiene.clean_span_boundary(text, abs_s, abs_e)
                if not clean_mention:
                    continue

                canonical = Canonicalizer.build_canonical_name(clean_mention, aligned_type, language, adapter=adapter)

                candidate = NERSpan(
                    mention=clean_mention,
                    canonical_name=canonical,
                    type=aligned_type,
                    start_char=clean_s,
                    end_char=clean_e,
                    confidence=conf,
                    source_model=self.backend_id,
                    raw_tag=entity_group,
                )
                if adapter.filter_span(text, candidate):
                    raw_spans.append(candidate)

        merged = SpanHygiene.merge_adjacent_particles(text, raw_spans, language=language, adapter=adapter)
        deduped = SpanHygiene.deduplicate_overlapping_spans(merged)
        return adapter.postprocess_spans(
            text=text,
            spans=deduped,
            allowed_types=allowed,
            source_model=self.backend_id,
            min_confidence=min_confidence,
        )


class StanzaNERBackend(BaseNERBackend):
    """Stanza neural pipeline backend for supported modern languages."""

    # official languages with pre-trained NER in Stanza.
    _SUPPORTED_NER_LANGS = {
        "ar", "bg", "ca", "da", "de", "en", "es", "fa", "fi", "fr",
        "he", "hi", "hu", "it", "ja", "mr", "nb", "nl", "nn", "ru",
        "sd", "sv", "th", "tr", "uk", "ur", "vi", "zh-hans", "zh-hant",
    }

    def __init__(
        self,
        language: str = "en",
        aligner: Optional[TypeAligner] = None,
        offline_mode: bool = False,
        target_device: Optional[Union[int, str]] = None,
    ):
        """Initialize Stanza backend."""
        super().__init__(backend_id=f"stanza:{language}", offline_mode=offline_mode, target_device=target_device)
        self.language = language
        self.aligner = aligner or TypeAligner()
        self.nlp = None

    def load(self) -> None:
        """Load Stanza pipeline."""
        if not STANZA_AVAILABLE:
            raise ImportError("stanza is required for StanzaNERBackend.")
        if self.language.lower() not in self._SUPPORTED_NER_LANGS:
            raise RuntimeError(
                f"Language '{self.language}' does not have an official Stanza NER processor. "
                f"Please route Greek, Latin, or unsupported languages to GLiNER or Hugging Face BERT."
            )
        logger.info(f"Loading Stanza pipeline for language: {self.language}")
        target_idx = 0
        if GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_primary_gpu"):
            target_idx = gpu_manager.get_primary_gpu()
        elif getattr(self, "target_device", None) is not None and isinstance(self.target_device, int):
            target_idx = self.target_device
        if TORCH_AVAILABLE and torch.cuda.is_available():
            try:
                torch.cuda.set_device(target_idx)
            except Exception:
                pass
        try:
            device_str = f"cuda:{target_idx}" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
            self.nlp = stanza.Pipeline(
                lang=self.language,
                processors="tokenize,ner",
                download_method=None if self.offline_mode else stanza.DownloadMethod.REUSE_RESOURCES,
                use_gpu=TORCH_AVAILABLE and torch.cuda.is_available(),
                device=device_str,
            )
            self.is_loaded = True
        except Exception as err:
            self.nlp = None
            self.is_loaded = False
            raise RuntimeError(f"Could not load Stanza NER pipeline for language '{self.language}': {err}") from err

    def unload(self) -> None:
        """Unload Stanza pipeline."""
        self.nlp = None
        super().unload()

    def extract(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        min_confidence: float = 0.45,
        language: str = "el",
    ) -> List[NERSpan]:
        """Extract entity mentions using Stanza pipeline."""
        if not self.nlp:
            self.load()

        allowed = {t.upper() for t in entity_types} if entity_types else {"PER", "LOC", "GRP"}
        adapter = self.get_adapter(language)
        feed_text = adapter.prepare_text(text)
        doc = self.nlp(feed_text)

        raw_spans: List[NERSpan] = []
        for ent in doc.ents:
            aligned_type = self.aligner.align_tag(ent.type)
            if not aligned_type or aligned_type not in allowed:
                continue

            clean_s, clean_e, clean_mention = SpanHygiene.clean_span_boundary(text, ent.start_char, ent.end_char)
            if not clean_mention:
                continue

            canonical = Canonicalizer.build_canonical_name(clean_mention, aligned_type, language, adapter=adapter)

            candidate = NERSpan(
                mention=clean_mention,
                canonical_name=canonical,
                type=aligned_type,
                start_char=clean_s,
                end_char=clean_e,
                confidence=1.0,
                source_model=self.backend_id,
                raw_tag=ent.type,
            )
            if adapter.filter_span(text, candidate):
                raw_spans.append(candidate)

        deduped = SpanHygiene.deduplicate_overlapping_spans(raw_spans)
        return adapter.postprocess_spans(
            text=text,
            spans=deduped,
            allowed_types=allowed,
            source_model=self.backend_id,
            min_confidence=min_confidence,
        )


class LLMFallbackNERBackend(BaseNERBackend):
    """Fallback entity extraction backend reusing a shared LLM generation function."""

    def __init__(
        self,
        backend_id: str,
        generate_fn: Callable[[str, Optional[str]], str],
        aligner: Optional[TypeAligner] = None,
        adapter_registry: Optional[LanguageAdapterRegistry] = None,
    ):
        """Initialize LLM fallback backend."""
        super().__init__(backend_id=backend_id, offline_mode=True, adapter_registry=adapter_registry)
        self.generate_fn = generate_fn
        self.aligner = aligner or TypeAligner()

    def extract(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        min_confidence: float = 0.45,
        language: str = "en",
    ) -> List[NERSpan]:
        """Extract entity spans across 3500-char chunks using multi-occurrence anchoring."""
        allowed = [t.upper() for t in entity_types] if entity_types else ["PER", "LOC", "GRP"]
        allowed_set = set(allowed)
        types_info = "\n".join([f"- {t}" for t in allowed])
        adapter = self.get_adapter(language)
        hint = adapter.llm_prompt_hint()
        hint_block = f"\n{hint}\n" if hint else ""

        chunks = chunk_text_micro(text, chunk_size=3500, overlap=350)
        all_spans: List[NERSpan] = []

        sys_prompt = (
            "You are an expert multilingual named entity recognition system. "
            "Identify named entities occurring in the text belonging strictly to the specified categories."
        )

        for c_start, c_end, chunk_text in chunks:
            user_prompt = (
                f"Extract all named entities from the text below matching these categories:\n{types_info}\n{hint_block}\n"
                f"Text:\n\"\"\"{chunk_text}\"\"\"\n\n"
                "Instructions:\n"
                "1. 'surface_mention': Exact substring as it appears character-for-character.\n"
                "2. 'canonical_name': Standard nominative encyclopedic form.\n"
                "3. 'context_quote': 3-6 word excerpt containing this mention.\n"
                "4. 'type': 'PER', 'LOC', or 'GRP'.\n"
                "Output strictly a JSON list of objects: [{\"surface_mention\": \"...\", \"canonical_name\": \"...\", \"type\": \"...\", \"context_quote\": \"...\"}]"
            )

            try:
                raw_resp = self.generate_fn(user_prompt, sys_prompt)
            except Exception as err:
                logger.warning(f"LLM extraction error: {err}")
                continue

            parsed = self._parse_json(raw_resp)
            surface_item_counts: Dict[str, int] = {}
            for _it in parsed:
                _sm = str(_it.get("surface_mention") or _it.get("mention", "")).strip().lower()
                if _sm:
                    surface_item_counts[_sm] = surface_item_counts.get(_sm, 0) + 1

            claimed_spans: Set[Tuple[int, int]] = set()
            for item in parsed:
                m = str(item.get("surface_mention") or item.get("mention", "")).strip()
                c = str(item.get("canonical_name") or m).strip()
                t = str(item.get("type", "")).strip().upper()
                quote = str(item.get("context_quote", "")).strip()

                aligned = self.aligner.align_tag(t)
                if not m or not aligned or aligned not in allowed_set:
                    continue

                # Prefer whole-word boundary matches first to avoid substring collisions.
                word_pat = re.compile(r"(?<!\w)" + re.escape(m) + r"(?!\w)")
                indices: List[Tuple[int, int]] = [match.span() for match in word_pat.finditer(chunk_text)]
                if not indices:
                    idx = chunk_text.find(m)
                    while idx != -1:
                        indices.append((idx, idx + len(m)))
                        idx = chunk_text.find(m, idx + 1)

                if not indices:
                    word_ci_pat = re.compile(r"(?<!\w)" + re.escape(m) + r"(?!\w)", re.IGNORECASE)
                    indices = [match.span() for match in word_ci_pat.finditer(chunk_text)]
                if not indices:
                    for match in re.finditer(re.escape(m), chunk_text, re.IGNORECASE):
                        indices.append(match.span())

                if not indices:
                    continue

                unclaimed = [sp for sp in indices if sp not in claimed_spans]
                if not unclaimed:
                    continue

                selected_ranges: List[Tuple[int, int]] = []
                # Anchor all unclaimed occurrences when the LLM listed a proper/non-Latin surface once.
                if surface_item_counts.get(m.lower(), 1) == 1 and len(m) >= 4 and (m[0].isupper() or not m.isascii()):
                    selected_ranges = unclaimed
                elif len(unclaimed) > 1 and quote:
                    q_idx = chunk_text.find(quote)
                    if q_idx != -1:
                        q_end = q_idx + len(quote)
                        for s_cand, e_cand in unclaimed:
                            if q_idx <= s_cand and e_cand <= q_end:
                                selected_ranges = [(s_cand, e_cand)]
                                break

                if not selected_ranges:
                    selected_ranges = [unclaimed[0]]

                for loc_s, loc_e in selected_ranges:
                    claimed_spans.add((loc_s, loc_e))
                    abs_s = c_start + loc_s
                    abs_e = c_start + loc_e

                    clean_s, clean_e, clean_mention = SpanHygiene.clean_span_boundary(text, abs_s, abs_e)
                    if clean_mention:
                        canonical_val = c or Canonicalizer.build_canonical_name(clean_mention, aligned, language, adapter=adapter)
                        candidate = NERSpan(
                            mention=clean_mention,
                            canonical_name=canonical_val,
                            type=aligned,
                            start_char=clean_s,
                            end_char=clean_e,
                            confidence=1.0,
                            source_model=self.backend_id,
                            raw_tag=t,
                        )
                        if adapter.filter_span(text, candidate):
                            all_spans.append(candidate)

        deduped = SpanHygiene.deduplicate_overlapping_spans(all_spans)
        return adapter.postprocess_spans(
            text=text,
            spans=deduped,
            allowed_types=allowed_set,
            source_model=self.backend_id,
            min_confidence=min_confidence,
        )

    @staticmethod
    def _parse_json(raw: str) -> List[Dict[str, Any]]:
        """Parse JSON entity array from model response."""
        cleaned = raw.strip()
        fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, re.DOTALL)
        if fence:
            cleaned = fence.group(1).strip()
        else:
            first = cleaned.find("[")
            last = cleaned.rfind("]")
            if first != -1 and last != -1 and last > first:
                cleaned = cleaned[first : last + 1].strip()

        try:
            res = json.loads(cleaned)
            if isinstance(res, list):
                return res
        except Exception:
            pass

        items = []
        for m in re.finditer(r"\{[^{}]*\}", raw):
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    items.append(obj)
            except Exception:
                continue
        return items


# ---------------------------------------------------------------------------
# Model registry and routing table
# ---------------------------------------------------------------------------

class NERModelRegistry:
    """Registry coordinating language-to-model routing, overrides, and airgapped model paths."""

    _GENERIC_MULTILINGUAL_MODELS: Set[str] = {
        "Babelscape/wikineural-multilingual-ner",
        "Davlan/xlm-roberta-large-ner-hrl",
        "impresso-project/ner-stacked-bert-multilingual",
        "urchade/gliner_multi-v2.1",
    }

    def __init__(
        self,
        offline_mode: bool = False,
        target_device: Optional[Union[int, str]] = None,
        adapter_registry: Optional[LanguageAdapterRegistry] = None,
    ):
        """Initialize default verified model routing table and language adapter registry."""
        self.offline_mode = offline_mode
        self.target_device = target_device
        self.aligner = TypeAligner()
        self.adapters = adapter_registry or LanguageAdapterRegistry(register_defaults=True)

        # default routes: language code -> list of candidate backend definitions.
        self._routes: Dict[str, List[Dict[str, Any]]] = {
            "la": [
                {"type": "latincy", "model_name": "la_core_web_lg"},
                {
                    "type": "latin_bert",
                    "model_name_or_path": "/home/pricie/frederic/RANLP_trainer/ranlp_workspace/Ner-Latin-RANLP/code/Herodotos_trained_lat_BERT_hypopt_params",
                    "tokenizer_path": "/home/pricie/frederic/RANLP_trainer/ranlp_workspace/latin-bert/models/subword_tokenizer_latin/latin.subword.encoder",
                },
                {
                    "type": "latin_bert",
                    "model_name_or_path": "/home/pricie/frederic/RANLP_trainer/ranlp_workspace/latin-bert/models/latin_bert",
                    "tokenizer_path": "/home/pricie/frederic/RANLP_trainer/ranlp_workspace/latin-bert/models/subword_tokenizer_latin/latin.subword.encoder",
                },
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
            ],
            "grc": [
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
                {"type": "hf", "model_name_or_path": "Davlan/xlm-roberta-large-ner-hrl"},
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
                {"type": "hf", "model_name_or_path": "amichailidis/bert-base-greek-uncased-v1-finetuned-ner"},
            ],
            "el": [
                {"type": "hf", "model_name_or_path": "amichailidis/bert-base-greek-uncased-v1-finetuned-ner"},
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
            ],
            "de": [
                {"type": "hf", "model_name_or_path": "impresso-project/ner-stacked-bert-multilingual"},
                {"type": "hf", "model_name_or_path": "Davlan/xlm-roberta-large-ner-hrl"},
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
            ],
            "fr": [
                {"type": "hf", "model_name_or_path": "Jean-Baptiste/camembert-ner"},
                {"type": "hf", "model_name_or_path": "impresso-project/ner-stacked-bert-multilingual"},
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
            ],
            "nl": [
                {"type": "hf", "model_name_or_path": "wietsedv/bert-base-dutch-cased-finetuned-conll2002-ner"},
                {"type": "hf", "model_name_or_path": "impresso-project/ner-stacked-bert-multilingual"},
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
            ],
            "en": [
                {"type": "hf", "model_name_or_path": "dslim/bert-base-NER"},
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
            ],
            "es": [
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
                {"type": "hf", "model_name_or_path": "Davlan/xlm-roberta-large-ner-hrl"},
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
            ],
            "it": [
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
                {"type": "hf", "model_name_or_path": "Davlan/xlm-roberta-large-ner-hrl"},
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
            ],
            "pt": [
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
                {"type": "hf", "model_name_or_path": "Davlan/xlm-roberta-large-ner-hrl"},
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
            ],
            "pl": [
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
                {"type": "hf", "model_name_or_path": "Davlan/xlm-roberta-large-ner-hrl"},
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
            ],
            "ru": [
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
                {"type": "hf", "model_name_or_path": "Davlan/xlm-roberta-large-ner-hrl"},
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
            ],
            "default": [
                {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
                {"type": "hf", "model_name_or_path": "Davlan/xlm-roberta-large-ner-hrl"},
                {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"},
            ],
        }

        # cached backend instances.
        self._backend_instances: Dict[str, BaseNERBackend] = {}

    def register_backend(self, key: str, backend: BaseNERBackend) -> None:
        """Register a custom or pre-instantiated backend instance."""
        self._backend_instances[key] = backend

    def set_language_route(self, language: str, backend_chain: List[Dict[str, Any]]) -> None:
        """Register candidate backend chain for a specific language code."""
        self._routes[language.lower()] = backend_chain

    def register_spacy_model(self, language: str, model_name: str) -> None:
        """Prepend an installed spaCy model to the routing chain for a language."""
        lang = (language or "en").strip().lower()
        spec_type = "latincy" if lang == "la" else "spacy"
        spec = {"type": spec_type, "model_name": model_name, "language": lang}
        existing = [
            s for s in self._routes.get(lang, [])
            if not (s.get("type") == spec_type and s.get("model_name") == model_name)
        ]
        self._routes[lang] = [spec] + existing

    def load_config_file(self, config_path: Union[str, Path]) -> None:
        """Load JSON configuration mapping languages or engine names to local directory paths."""
        p = Path(config_path)
        if not p.is_file():
            raise FileNotFoundError(f"NER configuration file not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if isinstance(cfg, dict):
            routes = cfg.get("routes", {})
            for lang, chain in routes.items():
                if isinstance(chain, list):
                    self.set_language_route(lang, chain)
            tag_mappings = cfg.get("tag_mappings", {})
            for raw, target in tag_mappings.items():
                self.aligner.register_mapping(raw, target)

    @staticmethod
    def _is_hf_model_available_offline(model_name_or_path: str) -> bool:
        """Check whether a Hugging Face repo or directory exists locally without network calls."""
        p = Path(model_name_or_path)
        if p.exists():
            return True
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        hub_dir = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
        repo_dir = hub_dir / f"models--{model_name_or_path.replace('/', '--')}"
        return repo_dir.exists()

    @staticmethod
    def _is_stanza_model_available_offline(lang: str) -> bool:
        """Check whether Stanza resources for a language exist locally on disk."""
        stanza_dir = Path(os.environ.get("STANZA_RESOURCES_DIR", Path.home() / "stanza_resources"))
        return (stanza_dir / lang.lower()).exists()

    def _is_spec_locally_available(self, spec: Dict[str, Any]) -> bool:
        """Check whether the runtime package and (when offline) local weights for a spec exist."""
        b_type = spec.get("type")
        if b_type == "custom":
            c_key = spec.get("key")
            return bool(c_key and c_key in self._backend_instances)
        if b_type == "latincy":
            if not SPACY_AVAILABLE:
                return False
            model_name = spec.get("model_name", "la_core_web_lg")
            return is_spacy_model_installed(model_name) or is_spacy_model_installed("la_core_web_sm")
        if b_type == "spacy":
            if not SPACY_AVAILABLE:
                return False
            model_name = spec.get("model_name", "")
            return is_spacy_model_installed(model_name)
        if b_type == "gliner":
            if not GLINER_AVAILABLE:
                return False
            if self.offline_mode or os.environ.get("HF_HUB_OFFLINE") == "1":
                return self._is_hf_model_available_offline(spec.get("model_name_or_path", "urchade/gliner_multi-v2.1"))
            return True
        if b_type == "stanza":
            if not STANZA_AVAILABLE:
                return False
            s_lang = spec.get("language", "en").lower()
            if s_lang not in StanzaNERBackend._SUPPORTED_NER_LANGS:
                return False
            if self.offline_mode:
                return self._is_stanza_model_available_offline(s_lang)
            return True
        if b_type == "hf":
            if not TRANSFORMERS_AVAILABLE:
                return False
            if self.offline_mode or os.environ.get("HF_HUB_OFFLINE") == "1":
                return self._is_hf_model_available_offline(spec.get("model_name_or_path", "Babelscape/wikineural-multilingual-ner"))
            return True
        if b_type == "latin_bert":
            if not TRANSFORMERS_AVAILABLE or not TORCH_AVAILABLE:
                return False
            m_path = Path(spec.get("model_name_or_path", ""))
            cfg_file = m_path / "config.json"
            if not cfg_file.is_file():
                return False
            # Require a token-classification head (id2label or TokenClassification architecture) rather than base MLM weights.
            try:
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
                archs = cfg_data.get("architectures") or []
                has_ner_head = any("TokenClassification" in str(a) for a in archs) or len(cfg_data.get("id2label", {})) > 2
                if not has_ner_head:
                    return False
            except Exception:
                return False
            t_path = Path(spec.get("tokenizer_path", m_path))
            try:
                _LatinSubwordTokenizer._resolve_encoder_file(t_path)
                return True
            except FileNotFoundError:
                return False
        return False

    def _is_language_specific_spec(self, spec: Dict[str, Any]) -> bool:
        """Return True when a spec targets a language-specific model rather than a generic multilingual one."""
        b_type = spec.get("type")
        if b_type in ("custom", "latincy", "latin_bert", "spacy", "stanza"):
            return True
        m_path = spec.get("model_name_or_path", "")
        return bool(m_path and m_path not in self._GENERIC_MULTILINGUAL_MODELS)

    def _attach_adapters(self, backend: BaseNERBackend) -> BaseNERBackend:
        """Ensure backend uses the registry's plug-and-play language adapter registry."""
        if getattr(self, "adapters", None) is not None:
            backend.adapter_registry = self.adapters
        return backend

    def _build_backend_from_spec(
        self,
        spec: Dict[str, Any],
        language: str,
    ) -> Optional[Tuple[str, BaseNERBackend]]:
        """Instantiate or retrieve a cached backend matching a routing specification."""
        b_type = spec.get("type")
        if b_type == "custom":
            c_key = spec.get("key")
            if c_key and c_key in self._backend_instances:
                return c_key, self._backend_instances[c_key]
            return None

        if b_type == "latincy" and SPACY_AVAILABLE:
            model_name = spec.get("model_name", "la_core_web_lg")
            key = f"latincy:{model_name}"
            if key not in self._backend_instances:
                self._backend_instances[key] = LatinCyBackend(
                    model_name=model_name,
                    aligner=self.aligner,
                    offline_mode=self.offline_mode,
                    target_device=self.target_device,
                )
            return key, self._backend_instances[key]

        if b_type == "spacy" and SPACY_AVAILABLE:
            model_name = spec.get("model_name", "en_core_web_sm")
            s_lang = spec.get("language", language)
            key = f"spacy:{model_name}"
            if key not in self._backend_instances:
                self._backend_instances[key] = SpacyNERBackend(
                    model_name=model_name,
                    aligner=self.aligner,
                    offline_mode=self.offline_mode,
                    target_device=self.target_device,
                    default_language=s_lang,
                )
            return key, self._backend_instances[key]

        if b_type == "gliner" and GLINER_AVAILABLE:
            m_path = spec.get("model_name_or_path", "urchade/gliner_multi-v2.1")
            key = f"gliner:{m_path}"
            if key not in self._backend_instances:
                self._backend_instances[key] = GLiNERBackend(
                    model_name_or_path=m_path,
                    aligner=self.aligner,
                    offline_mode=self.offline_mode,
                    target_device=self.target_device,
                )
            return key, self._backend_instances[key]

        if b_type == "stanza" and STANZA_AVAILABLE:
            s_lang = spec.get("language", language or "en")
            if s_lang.lower() in StanzaNERBackend._SUPPORTED_NER_LANGS:
                key = f"stanza:{s_lang}"
                if key not in self._backend_instances:
                    self._backend_instances[key] = StanzaNERBackend(
                        language=s_lang,
                        aligner=self.aligner,
                        offline_mode=self.offline_mode,
                        target_device=self.target_device,
                    )
                return key, self._backend_instances[key]

        if b_type == "hf" and TRANSFORMERS_AVAILABLE:
            m_path = spec.get("model_name_or_path", "Babelscape/wikineural-multilingual-ner")
            key = f"hf:{m_path}"
            if key not in self._backend_instances:
                self._backend_instances[key] = TransformerNERBackend(
                    model_name_or_path=m_path,
                    aligner=self.aligner,
                    offline_mode=self.offline_mode,
                    target_device=self.target_device,
                )
            return key, self._backend_instances[key]

        if b_type == "latin_bert" and TRANSFORMERS_AVAILABLE and TORCH_AVAILABLE:
            m_path = spec.get("model_name_or_path", "")
            t_path = spec.get("tokenizer_path")
            key = f"latin_bert:{m_path}"
            if key not in self._backend_instances:
                self._backend_instances[key] = LatinBertNERBackend(
                    model_name_or_path=m_path,
                    tokenizer_path=t_path,
                    aligner=self.aligner,
                    offline_mode=self.offline_mode,
                    target_device=self.target_device,
                )
            return key, self._backend_instances[key]

        return None

    def resolve_backend_chain_for_language(
        self,
        language: str,
        engine_override: Optional[str] = None,
        llm_fallback: Optional[BaseNERBackend] = None,
    ) -> List[Tuple[str, BaseNERBackend, bool]]:
        """Return ordered candidate backends as (backend_key, backend_instance, is_generic_fallback)."""
        lang = (language or "en").lower()
        candidates: List[Tuple[str, BaseNERBackend, bool]] = []
        seen_keys: Set[str] = set()

        def _append_candidate(key: str, backend: BaseNERBackend, is_generic: bool) -> None:
            if key not in seen_keys:
                seen_keys.add(key)
                candidates.append((key, backend, is_generic))

        def _append_specs(specs: List[Dict[str, Any]], force_generic: bool = False) -> None:
            for spec in specs:
                if not self._is_spec_locally_available(spec):
                    continue
                built = self._build_backend_from_spec(spec, lang)
                if built is None:
                    continue
                b_key, b_inst = built
                is_generic = force_generic or (not self._is_language_specific_spec(spec))
                _append_candidate(b_key, b_inst, is_generic)

        # 1. explicit engine override or registered custom key.
        if engine_override and engine_override != "Auto (language-routed)":
            if engine_override in self._backend_instances:
                _append_candidate(engine_override, self._backend_instances[engine_override], False)
                return candidates
            eng = engine_override.lower()
            if eng in self._backend_instances:
                _append_candidate(eng, self._backend_instances[eng], False)
                return candidates

            if "spacy" in eng:
                installed_pkg = get_installed_spacy_model_for_language(lang)
                if installed_pkg:
                    built = self._build_backend_from_spec({"type": "spacy", "model_name": installed_pkg, "language": lang}, lang)
                    if built:
                        _append_candidate(built[0], built[1], False)

            if "latincy" in eng and SPACY_AVAILABLE and (is_spacy_model_installed("la_core_web_lg") or is_spacy_model_installed("la_core_web_sm")):
                built = self._build_backend_from_spec({"type": "latincy", "model_name": "la_core_web_lg"}, lang)
                if built:
                    _append_candidate(built[0], built[1], False)

            if ("latinbert" in eng or "latin_bert" in eng or "ranlp" in eng) and TRANSFORMERS_AVAILABLE and TORCH_AVAILABLE:
                for spec in self._routes.get(lang, []):
                    if spec.get("type") == "latin_bert" and self._is_spec_locally_available(spec):
                        built = self._build_backend_from_spec(spec, lang)
                        if built:
                            _append_candidate(built[0], built[1], False)

            if "gliner" in eng and GLINER_AVAILABLE:
                spec = {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"}
                if self._is_spec_locally_available(spec):
                    built = self._build_backend_from_spec(spec, lang)
                    if built:
                        _append_candidate(built[0], built[1], True)

            if ("roberta" in eng or "wikineural" in eng) and TRANSFORMERS_AVAILABLE:
                spec = {"type": "hf", "model_name_or_path": "Babelscape/wikineural-multilingual-ner"}
                if self._is_spec_locally_available(spec):
                    built = self._build_backend_from_spec(spec, lang)
                    if built:
                        _append_candidate(built[0], built[1], True)

            if "hipe" in eng and TRANSFORMERS_AVAILABLE:
                spec = {"type": "hf", "model_name_or_path": "impresso-project/ner-stacked-bert-multilingual"}
                if self._is_spec_locally_available(spec):
                    built = self._build_backend_from_spec(spec, lang)
                    if built:
                        _append_candidate(built[0], built[1], True)

            if "greek" in eng:
                _append_specs([
                    {"type": "gliner", "model_name_or_path": "urchade/gliner_multi-v2.1"},
                    {"type": "hf", "model_name_or_path": "Davlan/xlm-roberta-large-ner-hrl"},
                    {"type": "hf", "model_name_or_path": "amichailidis/bert-base-greek-uncased-v1-finetuned-ner"},
                    {"type": "hf", "model_name_or_path": "amichailidis/bert-base-greek-uncased-v1-ner"},
                ])

            if ("qwen" in eng or "gemini" in eng or "fallback" in eng) and llm_fallback:
                _append_candidate(llm_fallback.backend_id, llm_fallback, True)

            if candidates:
                if llm_fallback:
                    _append_candidate(llm_fallback.backend_id, llm_fallback, True)
                return candidates

        # 2. check for an installed spaCy model matching the detected language first.
        installed_spacy = get_installed_spacy_model_for_language(lang)
        if installed_spacy:
            spec_type = "latincy" if lang == "la" else "spacy"
            built = self._build_backend_from_spec({"type": spec_type, "model_name": installed_spacy, "language": lang}, lang)
            if built:
                _append_candidate(built[0], built[1], False)

        # 3. language-specific routing table.
        if lang in self._routes:
            _append_specs(self._routes[lang])

        # 4. generic multilingual chain fallback before falling back to LLM.
        _append_specs(self._routes.get("default", []), force_generic=True)

        # 5. LLM fallback as final safety net.
        if llm_fallback:
            _append_candidate(llm_fallback.backend_id, llm_fallback, True)

        if not candidates:
            raise RuntimeError(
                f"No available NER backend found for language '{lang}'. "
                "Install spacy/latincy, gliner, or transformers, or supply an LLM fallback."
            )

        for _, b_inst, _ in candidates:
            self._attach_adapters(b_inst)

        return candidates

    def resolve_backend_for_language(
        self,
        language: str,
        engine_override: Optional[str] = None,
        llm_fallback: Optional[BaseNERBackend] = None,
    ) -> Tuple[str, BaseNERBackend]:
        """Resolve the best available backend instance for a language, respecting engine overrides."""
        chain = self.resolve_backend_chain_for_language(
            language=language,
            engine_override=engine_override,
            llm_fallback=llm_fallback,
        )
        b_key, b_inst, _ = chain[0]
        return b_key, b_inst


# ---------------------------------------------------------------------------
# Batch scheduler
# ---------------------------------------------------------------------------

class BatchNERScheduler:
    """Schedules language-grouped batch entity extraction minimizing model load transitions."""

    def __init__(
        self,
        registry: NERModelRegistry,
        detector: LanguageDetector,
        cache_dir: Optional[Union[str, Path]] = ".cache",
        enable_mixed_script_routing: bool = True,
        min_mixed_script_chars: int = 6,
    ):
        """Initialize batch scheduler."""
        self.registry = registry
        self.detector = detector
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.enable_mixed_script_routing = enable_mixed_script_routing
        self.min_mixed_script_chars = min_mixed_script_chars
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _build_fallback_notice(
        language: str,
        backend_key: str,
        is_generic_fallback: bool,
        is_llm_fallback: bool,
        recommended_spacy: List[str],
    ) -> Optional[str]:
        """Construct a human-readable notice when a dedicated language model is missing."""
        if not is_generic_fallback:
            return None
        if is_llm_fallback:
            msg = (
                f"No dedicated or local generic multilingual NER model is installed for language '{language}'. "
                f"Using LLM fallback '{backend_key}'."
            )
        else:
            msg = (
                f"No dedicated or spaCy NER model is installed for language '{language}'. "
                f"Using generic multilingual NER model '{backend_key}'."
            )
        if recommended_spacy:
            msg += f" Compatible spaCy models you can install: {', '.join(recommended_spacy)}."
        return msg

    def schedule_and_extract(
        self,
        documents: List[BatchDocumentInput],
        entity_types: Optional[List[str]] = None,
        min_confidence: float = 0.45,
        engine_override: Optional[str] = None,
        llm_fallback: Optional[BaseNERBackend] = None,
        checkpoint_name: str = "ner_batch_spans.jsonl",
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> List[DocumentNERResult]:
        """Process batch of documents grouped by backend, loading each backend exactly once."""
        if not documents:
            return []

        total_docs = len(documents)
        custom_resolver_patched = (
            getattr(self.registry, "__dict__", {}).get("resolve_backend_for_language") is not None
            or type(self.registry).resolve_backend_for_language is not NERModelRegistry.resolve_backend_for_language
        )

        # 1. detect language for each document, segment mixed scripts if enabled, and partition by resolved backend.
        doc_meta: List[Dict[str, Any]] = []
        work_items: List[Dict[str, Any]] = []
        backend_groups: Dict[str, List[int]] = {}

        def _resolve_chain(target_lang: str) -> List[Tuple[str, BaseNERBackend, bool]]:
            if custom_resolver_patched:
                b_key, b_inst = self.registry.resolve_backend_for_language(
                    language=target_lang,
                    engine_override=engine_override,
                    llm_fallback=llm_fallback,
                )
                return [(b_key, b_inst, b_inst is llm_fallback)]
            return self.registry.resolve_backend_chain_for_language(
                language=target_lang,
                engine_override=engine_override,
                llm_fallback=llm_fallback,
            )

        for idx, doc in enumerate(documents):
            if progress_callback:
                progress_callback(f"Detecting language (text {idx + 1} of {total_docs})")
            if doc.forced_language and doc.forced_language != "auto":
                lang = doc.forced_language.strip().lower()
                conf = 1.0
                det_backend = "forced"
            else:
                lang, conf = self.detector.detect(doc.text)
                det_backend = getattr(self.detector, "last_backend_used", "")

            if self.enable_mixed_script_routing:
                segments = segment_multilingual_text(
                    doc.text,
                    primary_lang=lang,
                    detector=self.detector,
                    min_secondary_chars=self.min_mixed_script_chars,
                )
            else:
                segments = [(0, len(doc.text), lang, doc.text)]

            chains_by_lang: Dict[str, List[Tuple[str, BaseNERBackend, bool]]] = {}
            for _, _, seg_lang, _ in segments:
                if seg_lang not in chains_by_lang:
                    chains_by_lang[seg_lang] = _resolve_chain(seg_lang)

            if lang in chains_by_lang:
                primary_chain = chains_by_lang[lang]
            else:
                # If segments all routed to a refined language (e.g. el -> grc), avoid resolving unused lang.
                primary_chain = chains_by_lang[segments[0][2]]
            primary_key, _, primary_generic = primary_chain[0]
            rec_spacy = get_recommended_spacy_models(lang)

            doc_meta.append({
                "doc_idx": idx,
                "doc": doc,
                "language": lang,
                "lang_conf": conf,
                "detector_backend": det_backend,
                "primary_backend_key": primary_key,
                "is_generic_fallback": primary_generic,
                "recommended_spacy": rec_spacy,
                "segment_count": len(segments),
                "segment_spans": [],
                "used_models": [],
                "notices": [],
            })

            for seg_idx, (seg_start, seg_end, seg_lang, seg_text) in enumerate(segments):
                chain = chains_by_lang[seg_lang]
                b_key, b_inst, is_generic = chain[0]
                work_idx = len(work_items)
                work_items.append({
                    "work_idx": work_idx,
                    "doc_idx": idx,
                    "seg_idx": seg_idx,
                    "seg_start": seg_start,
                    "seg_end": seg_end,
                    "seg_text": seg_text,
                    "language": seg_lang,
                    "backend_key": b_key,
                    "backend_instance": b_inst,
                    "is_generic_fallback": is_generic,
                    "candidate_chain": chain,
                    "recommended_spacy": get_recommended_spacy_models(seg_lang),
                })
                backend_groups.setdefault(b_key, []).append(work_idx)

        # track unique detected languages across work items in order of appearance.
        detected_languages: List[str] = []
        for w in work_items:
            l = w["language"]
            if l not in detected_languages:
                detected_languages.append(l)
        total_lang_groups = len(detected_languages)

        # map each language to its work item indices.
        lang_to_work_indices: Dict[str, List[int]] = {}
        for w_idx, w in enumerate(work_items):
            lang_to_work_indices.setdefault(w["language"], []).append(w_idx)

        # order backends so all languages using the same backend execute in a contiguous block.
        backend_order: List[str] = []
        for l in detected_languages:
            b_k = work_items[lang_to_work_indices[l][0]]["backend_key"]
            if b_k not in backend_order:
                backend_order.append(b_k)

        # 2. results accumulator indexed by original document order.
        final_results: List[Optional[DocumentNERResult]] = [None] * len(documents)

        # 3. check cache checkpoint if enabled (for single-segment documents, preserving exact cache format).
        checkpoint_path = (self.cache_dir / checkpoint_name) if self.cache_dir else None
        cached_docs: Dict[str, Dict[str, Any]] = {}
        if checkpoint_path and checkpoint_path.is_file():
            try:
                with open(checkpoint_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            obj = json.loads(line)
                            d_hash = obj.get("doc_hash")
                            if d_hash:
                                cached_docs[d_hash] = obj
            except Exception as err:
                logger.warning(f"Could not read batch cache checkpoint: {err}")

        # 4. execute group-by-group respecting backend lifecycle.
        logged_notices: Set[str] = set()
        for b_key in backend_order:
            member_indices = backend_groups[b_key]
            first_work = work_items[member_indices[0]]
            backend = first_work["backend_instance"]
            active_key = b_key
            loaded_via_fallback = False

            logger.info(f"Loading NER backend '{active_key}' for {len(member_indices)} work item(s)...")
            try:
                backend.load()
            except Exception as load_err:
                logger.error(f"Failed to load NER backend '{active_key}': {load_err}")
                recovered = False
                for cand_key, cand_inst, _ in first_work.get("candidate_chain", []):
                    if cand_key == active_key:
                        continue
                    try:
                        logger.warning(f"Falling back from '{active_key}' to '{cand_key}'...")
                        cand_inst.load()
                        backend = cand_inst
                        active_key = cand_key
                        loaded_via_fallback = True
                        recovered = True
                        break
                    except Exception as next_err:
                        logger.warning(f"Fallback NER backend '{cand_key}' also failed to load: {next_err}")
                if not recovered:
                    if llm_fallback and backend is not llm_fallback:
                        logger.warning(f"Falling back to '{llm_fallback.backend_id}' for backend group '{active_key}'")
                        backend = llm_fallback
                        backend.load()
                        active_key = llm_fallback.backend_id
                        loaded_via_fallback = True
                    else:
                        raise

            try:
                langs_in_backend = [l for l in detected_languages if work_items[lang_to_work_indices[l][0]]["backend_key"] == b_key]
                for lang_code in langs_in_backend:
                    g_idx = detected_languages.index(lang_code) + 1
                    w_indices_for_lang = lang_to_work_indices[lang_code]
                    total_in_lang = len(w_indices_for_lang)

                    for t_idx, w_idx in enumerate(w_indices_for_lang, start=1):
                        if progress_callback:
                            progress_callback(
                                f"Extracting NER-spans: {lang_code} (group {g_idx} of {total_lang_groups}) (text {t_idx} of {total_in_lang})"
                            )

                        work = work_items[w_idx]
                        meta = doc_meta[work["doc_idx"]]
                        doc_in = meta["doc"]
                        is_single_seg = meta["segment_count"] == 1

                        is_generic = work["is_generic_fallback"] or loaded_via_fallback or (backend is llm_fallback)
                        notice = self._build_fallback_notice(
                            language=work["language"],
                            backend_key=active_key,
                            is_generic_fallback=is_generic,
                            is_llm_fallback=(backend is llm_fallback),
                            recommended_spacy=work["recommended_spacy"],
                        )
                        if notice and notice not in logged_notices:
                            logged_notices.add(notice)
                            logger.warning(notice)

                        doc_hash = hashlib.sha256(
                            (f"ner_v2|{min_confidence:.4f}|" + doc_in.text + meta["language"] + active_key + str(entity_types)).encode("utf-8")
                        ).hexdigest()

                        if is_single_seg and doc_hash in cached_docs:
                            c_data = cached_docs[doc_hash]
                            spans = [
                                NERSpan(
                                    mention=s["mention"],
                                    canonical_name=s["canonical_name"],
                                    type=s["type"],
                                    start_char=s["start_char"],
                                    end_char=s["end_char"],
                                    confidence=s.get("confidence", 1.0),
                                    source_model=s.get("source_model", active_key),
                                    raw_tag=s.get("raw_tag", ""),
                                )
                                for s in c_data.get("spans", [])
                            ]
                            final_results[work["doc_idx"]] = DocumentNERResult(
                                document_id=doc_in.document_id,
                                text=doc_in.text,
                                detected_language=c_data.get("detected_language", meta["language"]),
                                language_confidence=c_data.get("language_confidence", meta["lang_conf"]),
                                model_used=f"{active_key} (cached)",
                                spans=spans,
                                detector_backend=c_data.get("detector_backend", meta["detector_backend"]),
                                fallback_notice=c_data.get("fallback_notice", notice),
                                recommended_spacy_models=c_data.get("recommended_spacy_models", meta["recommended_spacy"]),
                            )
                            continue

                        used_model_key = active_key
                        doc_notice = notice
                        try:
                            extracted_spans = backend.extract(
                                text=work["seg_text"],
                                entity_types=entity_types,
                                min_confidence=min_confidence,
                                language=work["language"],
                            )
                        except Exception as ext_err:
                            logger.warning(f"Extraction error with backend '{active_key}' on document '{doc_in.document_id}': {ext_err}")
                            if llm_fallback and backend is not llm_fallback:
                                try:
                                    extracted_spans = llm_fallback.extract(
                                        text=work["seg_text"],
                                        entity_types=entity_types,
                                        min_confidence=min_confidence,
                                        language=work["language"],
                                    )
                                    used_model_key = llm_fallback.backend_id
                                    doc_notice = self._build_fallback_notice(
                                        language=work["language"],
                                        backend_key=used_model_key,
                                        is_generic_fallback=True,
                                        is_llm_fallback=True,
                                        recommended_spacy=work["recommended_spacy"],
                                    )
                                    if doc_notice and doc_notice not in logged_notices:
                                        logged_notices.add(doc_notice)
                                        logger.warning(doc_notice)
                                except Exception as fb_err:
                                    logger.error(f"Fallback extraction also failed: {fb_err}")
                                    extracted_spans = []
                            else:
                                extracted_spans = []

                        seg_offset = work["seg_start"]
                        if seg_offset:
                            for sp in extracted_spans:
                                sp.start_char += seg_offset
                                sp.end_char += seg_offset

                        meta["segment_spans"].extend(extracted_spans)
                        if used_model_key not in meta["used_models"]:
                            meta["used_models"].append(used_model_key)
                        if doc_notice and doc_notice not in meta["notices"]:
                            meta["notices"].append(doc_notice)

                        if is_single_seg:
                            doc_res = DocumentNERResult(
                                document_id=doc_in.document_id,
                                text=doc_in.text,
                                detected_language=meta["language"],
                                language_confidence=meta["lang_conf"],
                                model_used=used_model_key,
                                spans=extracted_spans,
                                detector_backend=meta["detector_backend"],
                                fallback_notice=doc_notice,
                                recommended_spacy_models=meta["recommended_spacy"],
                            )
                            final_results[work["doc_idx"]] = doc_res
                            if checkpoint_path:
                                try:
                                    with open(checkpoint_path, "a", encoding="utf-8") as out_f:
                                        record = doc_res.to_dict()
                                        record["doc_hash"] = doc_hash
                                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                                except Exception as c_err:
                                    logger.warning(f"Could not append to checkpoint: {c_err}")

            finally:
                logger.info(f"Unloading NER backend '{active_key}' and freeing GPU memory.")
                backend.unload()

        # assemble any multi-segment (mixed-script) documents.
        for meta in doc_meta:
            d_idx = meta["doc_idx"]
            if final_results[d_idx] is None:
                doc_in = meta["doc"]
                deduped = SpanHygiene.deduplicate_overlapping_spans(meta["segment_spans"])
                combined_model = " + ".join(meta["used_models"]) if meta["used_models"] else meta["primary_backend_key"]
                combined_notice = " | ".join(meta["notices"]) if meta["notices"] else None
                final_results[d_idx] = DocumentNERResult(
                    document_id=doc_in.document_id,
                    text=doc_in.text,
                    detected_language=meta["language"],
                    language_confidence=meta["lang_conf"],
                    model_used=combined_model,
                    spans=deduped,
                    detector_backend=meta["detector_backend"],
                    fallback_notice=combined_notice,
                    recommended_spacy_models=meta["recommended_spacy"],
                )

        return [r for r in final_results if r is not None]


# ---------------------------------------------------------------------------
# Pipeline facade
# ---------------------------------------------------------------------------

class NERPipeline:
    """Unified facade managing language identification, model routing, and batch extraction."""

    def __init__(
        self,
        llm_generate_fn: Optional[Callable[[str, Optional[str]], str]] = None,
        default_engine: str = "Auto (language-routed)",
        default_language: str = "auto",
        min_confidence: float = 0.45,
        offline_mode: bool = False,
        cache_dir: Optional[Union[str, Path]] = ".cache",
        target_device: Optional[Union[int, str]] = None,
        adapter_registry: Optional[LanguageAdapterRegistry] = None,
        enable_mixed_script_routing: bool = True,
    ):
        """Initialize NER pipeline facade."""
        self.default_engine = default_engine
        self.default_language = default_language
        self.min_confidence = min_confidence
        self.offline_mode = offline_mode
        self.target_device = target_device
        if self.target_device is None and GPU_MANAGER_AVAILABLE and hasattr(gpu_manager, "get_primary_gpu"):
            self.target_device = gpu_manager.get_primary_gpu()

        self.adapters = adapter_registry or LanguageAdapterRegistry(register_defaults=True)
        self.detector = LanguageDetector(forced_language=None if default_language == "auto" else default_language)
        self.registry = NERModelRegistry(
            offline_mode=offline_mode,
            target_device=self.target_device,
            adapter_registry=self.adapters,
        )
        self.scheduler = BatchNERScheduler(
            self.registry,
            self.detector,
            cache_dir=cache_dir,
            enable_mixed_script_routing=enable_mixed_script_routing,
        )

        self.llm_fallback = None
        if llm_generate_fn:
            self.llm_fallback = LLMFallbackNERBackend(
                "llm_fallback",
                generate_fn=llm_generate_fn,
                aligner=self.registry.aligner,
                adapter_registry=self.adapters,
            )

    def extract_document(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        forced_language: Optional[str] = None,
        engine_override: Optional[str] = None,
    ) -> DocumentNERResult:
        """Extract entity spans from an individual document."""
        doc_in = BatchDocumentInput(
            document_id="doc_single",
            text=text,
            forced_language=forced_language if (forced_language and forced_language != "auto") else (None if self.default_language == "auto" else self.default_language),
        )
        res_list = self.scheduler.schedule_and_extract(
            documents=[doc_in],
            entity_types=entity_types,
            min_confidence=self.min_confidence,
            engine_override=engine_override or self.default_engine,
            llm_fallback=self.llm_fallback,
        )
        return res_list[0] if res_list else DocumentNERResult("doc_single", text, "en", 0.0, "none", [])

    def extract_document_spans(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
        forced_language: Optional[str] = None,
        engine_override: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Convenience method returning spans in the dictionary format expected by the entity linkers."""
        doc_res = self.extract_document(
            text=text,
            entity_types=entity_types,
            forced_language=forced_language,
            engine_override=engine_override,
        )
        return [s.to_dict() for s in doc_res.spans]

    def extract_batch(
        self,
        documents: List[BatchDocumentInput],
        entity_types: Optional[List[str]] = None,
        engine_override: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> List[DocumentNERResult]:
        """Extract entity spans across a batch of documents using language grouping."""
        return self.scheduler.schedule_and_extract(
            documents=documents,
            entity_types=entity_types,
            min_confidence=self.min_confidence,
            engine_override=engine_override or self.default_engine,
            llm_fallback=self.llm_fallback,
            progress_callback=progress_callback,
        )


def get_ner_pipeline(
    llm_generate_fn: Optional[Callable[[str, Optional[str]], str]] = None,
    engine: str = "Auto (language-routed)",
    language: str = "auto",
    min_confidence: float = 0.45,
    offline_mode: bool = False,
    cache_dir: Optional[Union[str, Path]] = ".cache",
    target_device: Optional[Union[int, str]] = None,
    adapter_registry: Optional[LanguageAdapterRegistry] = None,
    enable_mixed_script_routing: bool = True,
) -> NERPipeline:
    """Factory function instantiating configured NER pipeline."""
    return NERPipeline(
        llm_generate_fn=llm_generate_fn,
        default_engine=engine,
        default_language=language,
        min_confidence=min_confidence,
        offline_mode=offline_mode,
        cache_dir=cache_dir,
        target_device=target_device,
        adapter_registry=adapter_registry,
        enable_mixed_script_routing=enable_mixed_script_routing,
    )
