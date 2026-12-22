"""
Preprocessor module for CoNLL-U style BIO-tagged TSV corpus files.
"""

import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def normalize_latin_for_matching(text: str) -> str:
    """Normalize Latin string for robust orthographic alignment."""
    if not text:
        return ""
    # decompose unicode accents and macrons (e.g. ā -> a).
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    cleaned = stripped.lower().strip()
    # normalize ligatures.
    cleaned = cleaned.replace("æ", "ae").replace("œ", "oe")
    # normalize classical u/v and i/j variations.
    cleaned = cleaned.replace("v", "u").replace("j", "i")
    # collapse consecutive duplicate consonants (e.g. tt -> t, ll -> l).
    cleaned = re.sub(r"([bcdfghklmnpqrstxz])\1+", r"\1", cleaned)
    # remove punctuation.
    cleaned = re.sub(r"[^\w\s]", "", cleaned)
    return cleaned

def normalize_entity_type(raw_type: Optional[str]) -> Optional[str]:
    """Map tagger entity category variants into canonical types (PER, LOC, GRP)."""
    if not raw_type:
        return None
    cleaned = raw_type.strip().upper()
    if cleaned in ("PERS", "PER", "PERSON"):
        return "PER"
    if cleaned in ("LOC", "LOCATION"):
        return "LOC"
    if cleaned in ("GRP", "GROUP", "ORG", "ORGANIZATION"):
        return "GRP"
    return cleaned


def parse_bio_tag(tag_str: str) -> Tuple[str, Optional[str]]:
    """Parse a BIO tag string into prefix (B, I, O) and normalized category."""
    cleaned = tag_str.strip()
    if not cleaned or cleaned in ("O", "_", "-"):
        return ("O", None)

    if "-" in cleaned:
        prefix, cat = cleaned.split("-", 1)
        prefix = prefix.upper()
        if prefix in ("B", "I"):
            return (prefix, normalize_entity_type(cat))
        return ("O", None)

    upper_tag = cleaned.upper()
    if upper_tag in ("B", "I"):
        return (upper_tag, None)

    return ("O", None)


class BioSentence:
    """Class representing a single sentence parsed from a BIO TSV file."""

    def __init__(self, sentence_id: str = "", metadata_text: str = ""):
        """Initialize sentence with identifier and optional comment text."""
        self.sentence_id = sentence_id
        self.metadata_text = metadata_text
        self.tokens: List[Dict[str, Any]] = []

    def add_token(
        self,
        token_id: str,
        word: str,
        raw_tag: str,
        space_after: bool = True,
    ) -> None:
        """Add a token with raw BIO tag and spacing information to the sentence."""
        self.tokens.append({
            "token_id": token_id,
            "word": word,
            "raw_tag": raw_tag,
            "space_after": space_after,
        })

    def _assemble_from_metadata(
        self,
        entity_spans: List[Tuple[int, int, str]],
    ) -> Optional[str]:
        """Align token-level entity spans directly onto original metadata text."""
        text = self.metadata_text
        if not text:
            return None

        token_char_spans: List[Optional[Tuple[int, int]]] = [None] * len(self.tokens)
        cur_pos = 0

        for idx, item in enumerate(self.tokens):
            w = item["word"]
            # 1. exact substring match starting around cur_pos.
            pos = text.find(w, cur_pos)
            if pos != -1 and pos - cur_pos < 60:
                token_char_spans[idx] = (pos, pos + len(w))
                cur_pos = pos + len(w)
                continue

            # 2. case-insensitive fallback search.
            pos = text.lower().find(w.lower(), cur_pos)
            if pos != -1 and pos - cur_pos < 60:
                token_char_spans[idx] = (pos, pos + len(w))
                cur_pos = pos + len(w)
                continue

            # 3. orthographic resilient search (u/v, single/double consonants, accents).
            norm_w = normalize_latin_for_matching(w)
            match_found = False
            for m in re.finditer(r"\b[\w\-]+\b", text[cur_pos:]):
                cand = m.group(0)
                norm_cand = normalize_latin_for_matching(cand)
                if norm_cand == norm_w or norm_cand.startswith(norm_w) or norm_w.startswith(norm_cand):
                    abs_start = cur_pos + m.start()
                    abs_end = cur_pos + m.end()
                    token_char_spans[idx] = (abs_start, abs_end)
                    cur_pos = abs_end
                    match_found = True
                    break

            if match_found:
                continue

            # 4. punctuation fallback without word boundaries.
            pos = text.find(w, cur_pos)
            if pos != -1:
                token_char_spans[idx] = (pos, pos + len(w))
                cur_pos = pos + len(w)
            else:
                # if punctuation character is omitted in text, allow skipping it if not an entity token.
                p_tag, _ = parse_bio_tag(item["raw_tag"])
                if p_tag == "O" and len(w) <= 2 and not w.isalnum():
                    token_char_spans[idx] = (cur_pos, cur_pos)
                else:
                    return None

        # verify all entity boundaries have valid character offsets.
        char_entity_spans: List[Tuple[int, int]] = []
        for start_tok, end_tok, _ in entity_spans:
            start_span = token_char_spans[start_tok]
            end_span = token_char_spans[end_tok]
            if start_span is None or end_span is None:
                return None
            char_entity_spans.append((start_span[0], max(start_span[1], end_span[1])))

        # sort spans by start character descending to insert tags from right to left.
        char_entity_spans.sort(key=lambda x: x[0], reverse=True)
        assembled = text
        for s_char, e_char in char_entity_spans:
            assembled = f"{assembled[:s_char]}<START>{assembled[s_char:e_char]}<END>{assembled[e_char:]}"

        return assembled

    def assemble_tagged_text(
        self,
        allowed_types: Optional[Set[str]] = None,
        source_name: str = "",
        verbose: bool = True,
    ) -> str:
        """Assemble sentence tokens into a line with <START> and <END> tags applying mistake correction.

        Correction and boundary rules:
        - O followed by I: Treat orphan I as B, log mistake warning to terminal.
        - Consecutive B tags (B B): Close first entity, immediately open second entity.
        - B followed by I of different type: Close previous entity, open new entity on mismatched tag.
        - Filter by allowed_types: If category is outside allowed_types, treat token as O.
        - Enclitic absorption: If entity token is followed immediately by an enclitic, absorb it into entity.
        """
        # enclitic absorption: absorb untagged enclitics into preceding entity.
        num_toks = len(self.tokens)
        for i in range(num_toks - 1):
            curr_p, curr_cat = parse_bio_tag(self.tokens[i]["raw_tag"])
            nxt_w = self.tokens[i + 1]["word"].lower().lstrip("-")
            nxt_p, _ = parse_bio_tag(self.tokens[i + 1]["raw_tag"])
            if curr_p in ("B", "I") and curr_cat and nxt_w in ("que", "ve", "ne", "ue"):
                if nxt_p == "O":
                    self.tokens[i + 1]["raw_tag"] = f"I-{curr_cat}"
                    self.tokens[i]["space_after"] = False

        in_entity = False
        current_type: Optional[str] = None
        entity_spans: List[Tuple[int, int, str]] = []
        cur_entity_start: Optional[int] = None

        for idx, item in enumerate(self.tokens):
            token_id = item["token_id"]
            word = item["word"]
            raw_tag = item["raw_tag"]

            prefix, ent_type = parse_bio_tag(raw_tag)

            # filter out entity types that are not in the allowed subset.
            if allowed_types is not None and ent_type is not None:
                if ent_type not in allowed_types:
                    prefix = "O"
                    ent_type = None

            if prefix == "O":
                if in_entity and cur_entity_start is not None and current_type is not None:
                    entity_spans.append((cur_entity_start, idx - 1, current_type))
                    in_entity = False
                    current_type = None
                    cur_entity_start = None

            elif prefix == "B":
                if in_entity and cur_entity_start is not None and current_type is not None:
                    entity_spans.append((cur_entity_start, idx - 1, current_type))
                in_entity = True
                current_type = ent_type
                cur_entity_start = idx

            elif prefix == "I":
                if not in_entity:
                    # tagger mistake: orphan I following O. Convert to B and report.
                    if verbose:
                        src_info = f"File: {source_name} | " if source_name else ""
                        sent_info = f"Sentence: {self.sentence_id} | " if self.sentence_id else ""
                        print(
                            f"[BIO tagger warning] {src_info}{sent_info}Token #{token_id} '{word}': "
                            f"orphan 'I' tag ('{raw_tag}') occurred after 'O'. Converted to 'B'."
                        )
                    in_entity = True
                    current_type = ent_type
                    cur_entity_start = idx
                else:
                    # check for category mismatch inside an ongoing entity.
                    if ent_type and current_type and ent_type != current_type:
                        if verbose:
                            src_info = f"File: {source_name} | " if source_name else ""
                            sent_info = f"Sentence: {self.sentence_id} | " if self.sentence_id else ""
                            print(
                                f"[BIO tagger warning] {src_info}{sent_info}Token #{token_id} '{word}': "
                                f"entity category switched from '{current_type}' to '{ent_type}'. Starting new entity."
                            )
                        if cur_entity_start is not None:
                            entity_spans.append((cur_entity_start, idx - 1, current_type))
                        cur_entity_start = idx
                        current_type = ent_type

        if in_entity and cur_entity_start is not None and current_type is not None:
            entity_spans.append((cur_entity_start, len(self.tokens) - 1, current_type))

        # strategy 1: align directly to original metadata text if available to avoid whitespace artifacts.
        if self.metadata_text:
            aligned_text = self._assemble_from_metadata(entity_spans)
            if aligned_text is not None:
                return aligned_text

        # strategy 2: token-based reconstruction respecting space_after and enclitic attachments.
        starts_entity = {s_idx: True for s_idx, _, _ in entity_spans}
        ends_entity = {e_idx: True for _, e_idx, _ in entity_spans}

        pieces: List[str] = []
        num_tokens = len(self.tokens)

        for i, item in enumerate(self.tokens):
            w = item["word"]
            space_after = item.get("space_after", True)

            # Latin enclitics check: if next token is enclitic or closing punctuation, omit trailing space.
            if i + 1 < num_tokens:
                next_w = self.tokens[i + 1]["word"]
                if next_w.lower().lstrip("-") in ("que", "ve", "ne", "ue"):
                    space_after = False
                elif next_w in (",", ".", ";", ":", "!", "?", ")", "]", "}"):
                    space_after = False

            if starts_entity.get(i):
                pieces.append("<START>")

            pieces.append(w)

            if ends_entity.get(i):
                pieces.append("<END>")

            if space_after and i + 1 < num_tokens:
                pieces.append(" ")

        line = "".join(pieces)
        line = re.sub(r"<START>\s+", "<START>", line)
        line = re.sub(r"\s+<END>", "<END>", line)
        return line


def finalize_sentence_tokens(sentence: BioSentence) -> None:
    """Fuse trailing enclitics and resolve token-level entity spans into unified tokens."""
    if not sentence.tokens:
        return

    fused_tokens: List[Dict[str, Any]] = []
    i = 0
    n = len(sentence.tokens)

    while i < n:
        curr = sentence.tokens[i]
        if i + 1 < n:
            nxt = sentence.tokens[i + 1]
            nxt_w = nxt["word"].lower().lstrip("-")
            is_enclitic = nxt_w in ("que", "ve", "ne", "ue")

            should_fuse = False
            if is_enclitic:
                if not curr.get("space_after", True) or nxt["word"].startswith("-"):
                    should_fuse = True
                elif sentence.metadata_text:
                    target_w = f"{curr['word']}{nxt['word'].lstrip('-')}"
                    norm_target = normalize_latin_for_matching(target_w)
                    norm_meta = normalize_latin_for_matching(sentence.metadata_text)
                    if norm_target in norm_meta:
                        should_fuse = True
                else:
                    should_fuse = True

            if should_fuse:
                comb_word = f"{curr['word']}{nxt['word'].lstrip('-')}"
                if sentence.metadata_text:
                    norm_comb = normalize_latin_for_matching(comb_word)
                    for m in re.finditer(r"\b[\w\-]+\b", sentence.metadata_text):
                        if normalize_latin_for_matching(m.group(0)) == norm_comb:
                            comb_word = m.group(0)
                            break

                c_p, c_t = parse_bio_tag(curr["raw_tag"])
                n_p, n_t = parse_bio_tag(nxt["raw_tag"])
                if c_p in ("B", "I") and c_t:
                    comb_tag = curr["raw_tag"]
                elif n_p in ("B", "I") and n_t:
                    comb_tag = nxt["raw_tag"]
                else:
                    comb_tag = "O"

                fused_tokens.append({
                    "token_id": f"{curr['token_id']}-{nxt['token_id']}",
                    "word": comb_word,
                    "raw_tag": comb_tag,
                    "space_after": nxt.get("space_after", True),
                })
                i += 2
                continue

        fused_tokens.append(curr)
        i += 1

    sentence.tokens = fused_tokens


def parse_bio_tsv_sentences(file_path: Path) -> List[BioSentence]:
    """Parse all sentences and token rows from a CoNLL-U style BIO TSV file."""
    sentences: List[BioSentence] = []
    current_sentence = BioSentence()
    active_mwt: Optional[Dict[str, Any]] = None

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                if current_sentence.tokens:
                    finalize_sentence_tokens(current_sentence)
                    sentences.append(current_sentence)
                    current_sentence = BioSentence()
                    active_mwt = None
                continue

            if stripped.startswith("#"):
                if stripped.startswith("# sent_id"):
                    parts = stripped.split("=", 1)
                    if len(parts) == 2:
                        current_sentence.sentence_id = parts[1].strip()
                elif stripped.startswith("# text"):
                    parts = stripped.split("=", 1)
                    if len(parts) == 2:
                        current_sentence.metadata_text = parts[1].strip()
                continue

            # split token row on tab or whitespace.
            cols = stripped.split("\t") if "\t" in stripped else re.split(r"\s+", stripped)
            if len(cols) < 2:
                continue

            token_id = cols[0].strip()

            # capture CoNLL-U multiword token ranges (e.g. 3-4 Bruttiisque).
            if "-" in token_id:
                parts = token_id.split("-")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    s_id, e_id = int(parts[0]), int(parts[1])
                    mwt_space = not any("SpaceAfter=No" in col for col in cols)
                    active_mwt = {
                        "s_id": s_id,
                        "e_id": e_id,
                        "word": cols[1].strip(),
                        "raw_tag": cols[-1].strip(),
                        "space_after": mwt_space,
                        "subtokens": [],
                    }
                continue

            if "." in token_id:
                # ignore empty/enhanced nodes.
                continue

            word = cols[1].strip()
            raw_tag = cols[-1].strip()
            has_space_after = not any("SpaceAfter=No" in col for col in cols)

            # check if this token belongs to an active multiword token range.
            if token_id.isdigit() and active_mwt is not None:
                t_num = int(token_id)
                if active_mwt["s_id"] <= t_num <= active_mwt["e_id"]:
                    active_mwt["subtokens"].append({
                        "token_id": token_id,
                        "word": word,
                        "raw_tag": raw_tag,
                        "space_after": has_space_after,
                    })

                    # when all subtokens for the MWT are gathered, emit the unified token.
                    if t_num == active_mwt["e_id"]:
                        mwt_word = active_mwt["word"]
                        p_tag, p_cat = parse_bio_tag(active_mwt["raw_tag"])
                        if p_tag in ("B", "I") and p_cat:
                            final_tag = active_mwt["raw_tag"]
                        else:
                            # inherit entity tag from constituent subtokens.
                            b_tag = None
                            i_tag = None
                            for sub in active_mwt["subtokens"]:
                                s_p, s_c = parse_bio_tag(sub["raw_tag"])
                                if s_p == "B" and s_c:
                                    b_tag = sub["raw_tag"]
                                    break
                                elif s_p == "I" and s_c and not i_tag:
                                    i_tag = sub["raw_tag"]
                            final_tag = b_tag or i_tag or "O"

                        final_space = has_space_after and active_mwt["space_after"]
                        current_sentence.add_token(
                            token_id=f"{active_mwt['s_id']}-{active_mwt['e_id']}",
                            word=mwt_word,
                            raw_tag=final_tag,
                            space_after=final_space,
                        )
                        active_mwt = None
                    continue

            current_sentence.add_token(
                token_id=token_id,
                word=word,
                raw_tag=raw_tag,
                space_after=has_space_after,
            )

    if current_sentence.tokens:
        finalize_sentence_tokens(current_sentence)
        sentences.append(current_sentence)

    return sentences


def preprocess_bio_tsv_file(
    input_file_path: Path,
    output_file_path: Optional[Path] = None,
    allowed_types: Optional[List[str]] = None,
    verbose: bool = True,
) -> str:
    """Process a single BIO TSV file and convert it into sentence-per-line text with <START>...<END> tags."""
    in_path = Path(input_file_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input TSV file not found: {in_path}")

    # normalize allowed category subset.
    allowed_set: Optional[Set[str]] = None
    if allowed_types:
        allowed_set = {normalize_entity_type(t) for t in allowed_types if normalize_entity_type(t)}

    sentences = parse_bio_tsv_sentences(in_path)
    lines: List[str] = []

    for s in sentences:
        assembled_line = s.assemble_tagged_text(
            allowed_types=allowed_set,
            source_name=in_path.name,
            verbose=verbose,
        )
        if assembled_line:
            lines.append(assembled_line)

    reconstructed_text = "\n".join(lines)

    if output_file_path:
        out_path = Path(output_file_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as out_f:
            out_f.write(reconstructed_text)
        if verbose:
            print(f"[BIO preprocessor] Preprocessed {in_path.name} -> {out_path} ({len(lines)} sentences).")

    return reconstructed_text


def preprocess_bio_tsv_directory(
    input_dir_path: Path,
    output_dir_path: Path,
    allowed_types: Optional[List[str]] = None,
    overwrite: bool = False,
    verbose: bool = True,
) -> List[Path]:
    """Batch preprocess all TSV files in a directory to sentence-per-line tagged text files."""
    in_dir = Path(input_dir_path)
    out_dir = Path(output_dir_path)
    if not in_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {in_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    generated_files: List[Path] = []

    # scan files once with case-insensitive suffix matching to avoid duplicate entries on case-insensitive filesystems.
    tsv_files = sorted([f for f in in_dir.iterdir() if f.is_file() and f.suffix.lower() in (".tsv", ".conllu", ".conll")])
    if verbose:
        print(f"[BIO preprocessor] Found {len(tsv_files)} CoNLL-U/TSV file(s) in {in_dir}.")

    for tsv_path in tsv_files:
        target_file = out_dir / f"{tsv_path.stem}.txt"
        if not overwrite and target_file.exists() and target_file.stat().st_size > 0:
            if verbose:
                print(f"[BIO preprocessor] Skipping {tsv_path.name}: {target_file.name} already exists.")
            generated_files.append(target_file)
            continue

        preprocess_bio_tsv_file(
            input_file_path=tsv_path,
            output_file_path=target_file,
            allowed_types=allowed_types,
            verbose=verbose,
        )
        generated_files.append(target_file)

    return generated_files


if __name__ == "__main__":
    import argparse

    cli_parser = argparse.ArgumentParser(description="Preprocessor for CoNLL-U style BIO-tagged TSV corpus files.")
    cli_parser.add_argument("--input_dir", type=str, default="BIO-files", help="Directory containing BIO TSV files.")
    cli_parser.add_argument("--output_dir", type=str, default="output_preprocessed", help="Directory to save preprocessed text files.")
    cli_parser.add_argument("--input_file", type=str, default=None, help="Single input TSV file to preprocess.")
    cli_parser.add_argument("--output_file", type=str, default=None, help="Output file for single file preprocessing.")
    cli_parser.add_argument("--types", nargs="*", default=None, help="Allowed entity types (e.g. PER LOC GRP).")
    cli_parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")

    cli_args = cli_parser.parse_args()

    if cli_args.input_file:
        preprocess_bio_tsv_file(
            input_file_path=Path(cli_args.input_file),
            output_file_path=Path(cli_args.output_file) if cli_args.output_file else None,
            allowed_types=cli_args.types,
            verbose=True,
        )
    else:
        preprocess_bio_tsv_directory(
            input_dir_path=Path(cli_args.input_dir),
            output_dir_path=Path(cli_args.output_dir),
            allowed_types=cli_args.types,
            overwrite=cli_args.overwrite,
            verbose=True,
        )

