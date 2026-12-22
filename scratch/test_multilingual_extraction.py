"""Verification script for multilingual language-agnostic chunked entity extraction in V6 and V7."""

import json
import os
import sys

# add parent directory to path.
sys.path.insert(0, os.path.abspath("."))

from gpt_entity_linkerV6 import (
    GPTEntityLinker as GPTEntityLinkerV6,
    chunk_text_with_overlap as chunk_text_v6,
)
from gpt_entity_linkerV7 import (
    GPTEntityLinker as GPTEntityLinkerV7,
    chunk_text_with_overlap as chunk_text_v7,
)


def test_chunking():
    """Verify that chunking handles arbitrary length text with overlap and boundary preservation."""
    sample_paragraph = "To jest pierwsze zdanie. To jest drugie zdanie. To jest trzecie zdanie.\n\n" * 50
    chunks_v6 = chunk_text_v6(sample_paragraph, chunk_size=500, overlap=50)
    chunks_v7 = chunk_text_v7(sample_paragraph, chunk_size=500, overlap=50)

    assert len(chunks_v6) > 1, f"Expected multiple chunks in V6, got {len(chunks_v6)}"
    assert len(chunks_v7) > 1, f"Expected multiple chunks in V7, got {len(chunks_v7)}"
    assert len(chunks_v6) == len(chunks_v7), "V6 and V7 chunk count mismatch"

    # verify offsets.
    for s, e, text in chunks_v6:
        assert sample_paragraph[s:e] == text, "Chunk text does not match slice"
    print("Chunking test passed successfully for both V6 and V7.")


def test_parser_resilience():
    """Verify that _parse_detected_entities handles robust JSON extraction, truncated arrays, and key orders."""
    test_json_complete = """```json
[
  {"surface_mention": "Krakowie", "canonical_name": "Kraków", "type": "LOC", "context_quote": "w pięknym Krakowie mieszkał"},
  {"surface_mention": "Adama Mickiewicza", "canonical_name": "Adam Mickiewicz", "type": "PER", "context_quote": "poezję Adama Mickiewicza czytano"}
]
```"""

    test_json_truncated = """
[
  {"surface_mention": "ERASMVS ROT.", "canonical_name": "Desiderius Erasmus", "type": "PER", "context_quote": "ERASMVS ROT. THOMAE MORO"},
  {"surface_mention": "THOMAE MORO", "canonical_name": "Thomas More", "type": "PER", "context_quote": "ERASMVS ROT. THOMAE MORO SVO"}
"""

    parsed_complete = GPTEntityLinkerV6._parse_detected_entities(test_json_complete, ["PER", "LOC", "GRP"])
    assert len(parsed_complete) == 2, f"Expected 2 parsed items, got {len(parsed_complete)}"
    assert parsed_complete[0]["surface_mention"] == "Krakowie"
    assert parsed_complete[0]["canonical_name"] == "Kraków"

    parsed_truncated = GPTEntityLinkerV7._parse_detected_entities(test_json_truncated, ["PER", "LOC", "GRP"])
    assert len(parsed_truncated) == 2, f"Expected 2 parsed items from truncated JSON, got {len(parsed_truncated)}"
    assert parsed_truncated[0]["surface_mention"] == "ERASMVS ROT."
    assert parsed_truncated[1]["surface_mention"] == "THOMAE MORO"
    print("Parser resilience test passed successfully for both V6 and V7.")


def test_polish_span_alignment():
    """Verify language-agnostic span alignment on inflected Polish text."""
    polish_text = "W pięknym Krakowie Adam Mickiewicz rozmawiał z Juliuszem Słowackim o losach Warszawy i całej Polski."

    # mock detected items as would be returned by extraction LLM.
    mock_detected = [
        {"surface_mention": "Krakowie", "canonical_name": "Kraków", "type": "LOC", "context_quote": "pięknym Krakowie Adam"},
        {"surface_mention": "Adam Mickiewicz", "canonical_name": "Adam Mickiewicz", "type": "PER", "context_quote": "Krakowie Adam Mickiewicz rozmawiał"},
        {"surface_mention": "Juliuszem Słowackim", "canonical_name": "Juliusz Słowacki", "type": "PER", "context_quote": "z Juliuszem Słowackim o"},
        {"surface_mention": "Warszawy", "canonical_name": "Warszawa", "type": "LOC", "context_quote": "losach Warszawy i"},
        {"surface_mention": "Polski", "canonical_name": "Polska", "type": "LOC", "context_quote": "całej Polski."},
    ]

    # test span alignment logic directly.
    linker = GPTEntityLinkerV6(model_name_or_path="mock", device="Google AI Studio (Gemini)")
    # override detect_entities to return mock_detected.
    linker.detect_entities = lambda txt, entity_types=None: mock_detected

    spans = linker.detect_entity_spans(polish_text, ["PER", "LOC", "GRP"])
    assert len(spans) == 5, f"Expected 5 Polish spans aligned, got {len(spans)}"

    for span in spans:
        s, e = span["start_char"], span["end_char"]
        assert polish_text[s:e] == span["mention"], f"Span slice '{polish_text[s:e]}' != mention '{span['mention']}'"
    print("Polish span alignment test passed successfully.")


def test_latin_sample_alignment():
    """Verify span alignment on Latin sample text with uppercase and inflected mentions."""
    with open("sample_text.txt", "r", encoding="utf-8") as f:
        latin_text = f.read()

    # mock detected items as would be returned by extraction LLM for sample_text.txt.
    mock_detected = [
        {"surface_mention": "ERASMVS ROT.", "canonical_name": "Desiderius Erasmus", "type": "PER", "context_quote": "ERASMVS ROT. THOMAE MORO"},
        {"surface_mention": "THOMAE MORO", "canonical_name": "Thomas More", "type": "PER", "context_quote": "ROT. THOMAE MORO SVO"},
        {"surface_mention": "Italia", "canonical_name": "Italy", "type": "LOC", "context_quote": "ex Italia in Angliam"},
        {"surface_mention": "Angliam", "canonical_name": "England", "type": "LOC", "context_quote": "Italia in Angliam reciperem"},
        {"surface_mention": "Democritum", "canonical_name": "Democritus", "type": "PER", "context_quote": "mortalium vita Democritum quendam"},
        {"surface_mention": "Ouidius", "canonical_name": "Ovid", "type": "PER", "context_quote": "Moretum, Nucem Ouidius; cum"},
        {"surface_mention": "Seneca", "canonical_name": "Seneca the Younger", "type": "PER", "context_quote": "cum Seneca Claudii luserit"},
        {"surface_mention": "Claudii", "canonical_name": "Claudius", "type": "PER", "context_quote": "Seneca Claudii luserit"},
        {"surface_mention": "Hieronymus", "canonical_name": "Saint Jerome", "type": "PER", "context_quote": "diuus meminit Hieronymus. Proinde"},
    ]

    linker_v6 = GPTEntityLinkerV6(model_name_or_path="mock", device="Google AI Studio (Gemini)")
    linker_v6.detect_entities = lambda txt, entity_types=None: mock_detected

    spans_v6 = linker_v6.detect_entity_spans(latin_text, ["PER", "LOC", "GRP"])
    assert len(spans_v6) == 9, f"Expected 9 Latin spans aligned in V6, got {len(spans_v6)}"

    for span in spans_v6:
        s, e = span["start_char"], span["end_char"]
        assert latin_text[s:e] == span["mention"], f"Span slice '{latin_text[s:e]}' != mention '{span['mention']}'"

    linker_v7 = GPTEntityLinkerV7(model_name_or_path="mock", device="Google AI Studio (Gemini)")
    linker_v7.detect_entities = lambda txt, entity_types=None: mock_detected

    spans_v7 = linker_v7.detect_entity_spans(latin_text, ["PER", "LOC", "GRP"])
    assert len(spans_v7) == 9, f"Expected 9 Latin spans aligned in V7, got {len(spans_v7)}"
    print("Latin span alignment test passed successfully for both V6 and V7.")


if __name__ == "__main__":
    test_chunking()
    test_parser_resilience()
    test_polish_span_alignment()
    test_latin_sample_alignment()
    print("\nALL VERIFICATION TESTS PASSED SUCCESSFULLY!")
