import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from utilities import gpu_manager
    GPU_MANAGER_AVAILABLE = True
except ImportError:
    GPU_MANAGER_AVAILABLE = False


# configure module logger with sentence case formatting.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def sanitize_model_name(model_name_or_path: str) -> str:
    """Convert a model name or path into a clean filesystem-friendly string."""
    name = Path(model_name_or_path).name if "/" in model_name_or_path or "\\" in model_name_or_path else model_name_or_path
    # replace slashes and special characters with underscores.
    clean_name = re.sub(r"[^\w\-\.]", "_", name)
    return clean_name.lower()


def load_profile_configuration(config_file: Path, profile_name: str) -> Dict[str, any]:
    """Load profile configuration dictionary from the JSON file."""
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with open(config_file, "r", encoding="utf-8") as file:
        configs = json.load(file)

    if profile_name not in configs:
        available = ", ".join(sorted(configs.keys()))
        raise KeyError(
            f"Profile '{profile_name}' not found in {config_file}. Available profiles: {available}"
        )

    return configs[profile_name]


class MultilingualWikiSummarizer:
    """Class to perform fact-dense summarization of multilingual wiki documents per subfolder."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct",
        profile_name: Optional[str] = None,
        device: str = "cuda",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        max_input_chars_per_file: int = 12000,
        max_context_tokens: int = 8192,
        max_new_tokens: int = 1024, 
        temperature: float = 0.1,
        trust_remote_code: bool = False,
    ):
        """Initialize the summarizer model, tokenizer, and generation settings."""
        self.model_name_or_path = model_name_or_path
        self.profile_name = profile_name
        self.device = device
        self.trust_remote_code = trust_remote_code
        self.max_input_chars_per_file = max_input_chars_per_file
        self.max_context_tokens = max_context_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        # use profile name for output naming if provided, otherwise clean model name.
        self.clean_model_name = sanitize_model_name(profile_name) if profile_name else sanitize_model_name(model_name_or_path)

        self.tokenizer = None
        self.model = None
        self._init_model(load_in_4bit=load_in_4bit, load_in_8bit=load_in_8bit)

    def _init_model(self, load_in_4bit: bool = False, load_in_8bit: bool = False) -> None:
        """Load tokenizer and causal language model with RTX 3090 24GB optimizations."""
        logger.info(f"Loading tokenizer for {self.model_name_or_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=self.trust_remote_code,
        )

        quantization_config = None
        if load_in_4bit:
            logger.info("Using 4-bit NF4 quantization for minimal VRAM usage.")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif load_in_8bit:
            logger.info("Using 8-bit quantization.")
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)

        torch_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        attn_impl = "sdpa" if hasattr(torch.nn.functional, "scaled_dot_product_attention") else "eager"

        logger.info(f"Loading language model on device {self.device} with attention implementation: {attn_impl}")
        if load_in_4bit or load_in_8bit:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                device_map="auto",
                torch_dtype=torch_dtype,
                quantization_config=quantization_config,
                attn_implementation=attn_impl,
                trust_remote_code=self.trust_remote_code,
            )
        elif self.device == "cuda":
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path,
                    device_map="auto",
                    torch_dtype=torch_dtype,
                    attn_implementation=attn_impl,
                    trust_remote_code=self.trust_remote_code,
                )
            except (ImportError, ValueError) as err:
                logger.info(f"Loading model directly onto cuda without device_map: {err}")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path,
                    torch_dtype=torch_dtype,
                    attn_implementation=attn_impl,
                    trust_remote_code=self.trust_remote_code,
                ).to("cuda")
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                torch_dtype=torch_dtype,
                trust_remote_code=self.trust_remote_code,
            )
        self.model.eval()
        logger.info("Language model successfully loaded and ready for summarization.")

    def _build_prompt(self, folder_name: str, wiki_texts: Dict[str, str]) -> str:
        """Construct a self-contained, fact-dense extraction prompt for the entity documents."""
        system_instruction = (
            "You are an expert multilingual knowledge extraction and ETL preparation system. "
            "Your task is to analyze multilingual Wikipedia texts about a single entity and generate a factually dense, "
            "canonical English summary optimized for downstream entity linking and knowledge graph ETL.\n\n"
            "Adhere strictly to these rules:\n"
            "1. Language requirement: The final summary MUST be written in English. Translate all foreign language "
            "descriptions, biographies, and facts into standard English. Original foreign names, titles, or aliases "
            "must be preserved in parentheses (for example: Italian: ...; German: ...; Russian: ...).\n"
            "2. No verbatim copying: Do not copy the raw Wikipedia source text verbatim. You must synthesize, condense, "
            "and rephrase the content into a cohesive factual summary.\n"
            "3. High-signal facts: Focus entirely on core facts: full names, aliases, entity type, dates of birth/death/events, "
            "places, roles, occupations, relationships, key accomplishments, identifiers, and major historical/scientific facts.\n"
            "4. Cross-lingual synthesis: Merge information from all provided language versions into a unified summary without repetition.\n"
            "5. Structure: Begin with a clear definition identifying the entity, its primary aliases, Wikidata ID, and classification, "
            "followed by 1-2 paragraphs detailing its major accomplishments and historical context.\n"
            "6. Exclusions: Discard conversational filler, stylistic fluff, section headers, bibliographies, references, and empty introductory phrases.\n"
            "7. Self-contained: Output only the synthesized factual summary. Do not include preambles, greetings, or meta-commentary."
        )

        documents_block = []
        for filename, content in wiki_texts.items():
            lang_code = filename.replace("wiki.txt", "").replace(".txt", "")
            documents_block.append(f"--- Document: {filename} (Language: {lang_code}) ---\n{content}\n")

        all_docs_str = "\n".join(documents_block)

        user_content = (
            f"Entity identifier / subfolder: {folder_name}\n\n"
            f"Multilingual source documents:\n"
            f"{all_docs_str}\n"
            "Instructions:\n"
            "Synthesize the source documents above into a fact-dense, structured English summary of this entity.\n"
            "- Write strictly in English (translating non-English sources while keeping name spellings in parentheses).\n"
            "- Do not copy the source text verbatim; condense and rephrase the facts.\n"
            "- Do not include pleasantries, meta-commentary, or preamble."
        )

        # apply chat template if available on tokenizer.
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content},
            ]
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            return f"System: {system_instruction}\n\nUser: {user_content}\n\nAssistant:"

    def _generate_text(self, prompt: str, max_new_tokens: int = 1024) -> str:
        """Run text generation with proper device placement."""
        target_device = self.model.device if hasattr(self.model, "device") else (torch.device("cuda") if self.device == "cuda" else torch.device("cpu"))
        inputs = self.tokenizer(prompt, return_tensors="pt").to(target_device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=self.temperature,
                do_sample=False if self.temperature == 0.0 else True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        summary_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        return summary_text

    def _summarize_via_condensation(self, folder_name: str, wiki_texts: Dict[str, str]) -> str:
        """Group documents into batches, condense each batch, then synthesize the final summary."""
        logger.info(f"Using grouped batch condensation for {folder_name} ({len(wiki_texts)} documents).")
        doc_items = list(wiki_texts.items())
        batch_size = 4
        condensed_notes: Dict[str, str] = {}

        for i in range(0, len(doc_items), batch_size):
            batch = dict(doc_items[i : i + batch_size])
            batch_names = ", ".join(batch.keys())
            try:
                prompt = self._build_prompt(folder_name, batch)
                note = self._generate_text(prompt, max_new_tokens=512)
                condensed_notes[f"batch_{i // batch_size + 1} ({batch_names})"] = note
            except Exception as err:
                logger.warning(f"Failed condensing batch {batch_names} for {folder_name}: {err}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if not condensed_notes:
            return f"Entity {folder_name}: Could not extract facts from documents."

        # final synthesis over condensed notes.
        prompt = self._build_prompt(folder_name, condensed_notes)
        try:
            final_summary = self._generate_text(prompt, max_new_tokens=self.max_new_tokens)
        except Exception as err:
            logger.error(f"Error during final synthesis for {folder_name}: {err}")
            final_summary = "\n".join(condensed_notes.values())

        return final_summary

    def summarize_folder(self, folder_name: str, wiki_texts: Dict[str, str]) -> str:
        """Generate a dense factual summary in a fast single pass, falling back to batch condensation on OOM."""
        if not wiki_texts:
            return "No text content available for summarization."

        total_chars = sum(len(c) for c in wiki_texts.values())

        # only use multi-call condensation if the entity is exceptionally massive (>80k chars or >8 documents).
        if len(wiki_texts) > 8 and total_chars > 80000:
            return self._summarize_via_condensation(folder_name, wiki_texts)

        # single-pass summarization (fast path for >99% of entities).
        try:
            prompt = self._build_prompt(folder_name, wiki_texts)
            summary_text = self._generate_text(prompt, max_new_tokens=self.max_new_tokens)
        except torch.OutOfMemoryError as oom_err:
            logger.warning(f"CUDA out of memory on single-pass for {folder_name} ({oom_err}). Switching to batch condensation.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            summary_text = self._summarize_via_condensation(folder_name, wiki_texts)

        return summary_text


def clean_wiki_text(text: str) -> str:
    """Remove boilerplate Wikipedia sections such as references, external links, and bibliographies."""
    section_patterns = [
        r"(?i)\n==+\s*(references|notes|citations|external links|see also|further reading|sources|bibliography|note e riferimenti|collegamenti esterni|bibliografia|voci correlate|notes et références|liens externes|weblinks|literatur|referencias|enlaces externos)\s*==+",
        r"(?i)\nNote e riferimenti\[modifica\s*\|\s*modifica wikitesto\]",
        r"(?i)\nReferences\[edit\]",
    ]
    cleaned = text
    for pattern in section_patterns:
        match = re.search(pattern, cleaned)
        if match:
            cleaned = cleaned[:match.start()].strip()
    return cleaned


def load_wiki_files_from_subfolder(
    subfolder_path: Path,
    max_chars_per_file: int,
) -> Dict[str, str]:
    """Read all xxwiki.txt or .txt files from a subfolder, stripping boilerplate sections."""
    wiki_texts: Dict[str, str] = {}

    matching_files = sorted(
        [p for p in subfolder_path.iterdir() if p.is_file() and (p.name.endswith("wiki.txt") or p.name.endswith(".txt"))]
    )

    for file_path in matching_files:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
                content = file.read().strip()
                if content:
                    cleaned_content = clean_wiki_text(content)
                    if len(cleaned_content) > max_chars_per_file:
                        cleaned_content = cleaned_content[:max_chars_per_file] + "\n... [content truncated for length]"
                    wiki_texts[file_path.name] = cleaned_content
        except Exception as err:
            logger.warning(f"Could not read {file_path}: {err}")

    return wiki_texts


def process_single_subfolder(
    folder_name: str,
    data_dir: Path,
    output_dir: Path,
    summarizer: MultilingualWikiSummarizer,
    overwrite: bool = False,
) -> bool:
    """Process a single subfolder and save its canonical summary."""
    subfolder_path = data_dir / folder_name
    if not subfolder_path.is_dir():
        logger.warning(f"Subfolder not found: {subfolder_path}")
        return False

    model_tag = summarizer.clean_model_name
    target_subfolder_dir = output_dir / model_tag / folder_name
    target_subfolder_dir.mkdir(parents=True, exist_ok=True)

    summary_file_path = target_subfolder_dir / "summary.txt"
    gpt_named_summary_path = target_subfolder_dir / f"gpt_{model_tag}_summary.txt"

    # check if already processed and overwrite is disabled.
    if not overwrite and summary_file_path.exists() and summary_file_path.stat().st_size > 0:
        return True

    # load wiki texts for current subfolder.
    wiki_texts = load_wiki_files_from_subfolder(
        subfolder_path=subfolder_path,
        max_chars_per_file=summarizer.max_input_chars_per_file,
    )

    if not wiki_texts:
        logger.warning(f"No wiki text found in {folder_name}")
        return False

    # generate self-contained summary without state leakage.
    summary_text = summarizer.summarize_folder(folder_name=folder_name, wiki_texts=wiki_texts)

    # save summary to summary.txt.
    with open(summary_file_path, "w", encoding="utf-8") as out_file:
        out_file.write(summary_text)

    # save summary to gpt_<gpt_name>_summary.txt as well.
    with open(gpt_named_summary_path, "w", encoding="utf-8") as out_file:
        out_file.write(summary_text)

    return True


def run_daemon_mode(
    data_dir: Path,
    output_dir: Path,
    summarizer: MultilingualWikiSummarizer,
    overwrite: bool = False,
) -> None:
    """Run worker in daemon mode, receiving folder tasks over stdin and reporting via stdout."""
    logger.info("Summarizer daemon started. Signaling readiness to orchestrator.")
    sys.stdout.write("[STATUS] READY\n")
    sys.stdout.flush()

    while True:
        line = sys.stdin.readline()
        if not line:
            break

        folder_name = line.strip()
        if not folder_name:
            continue

        if folder_name in ("[COMMAND] EXIT", "__EXIT__"):
            logger.info("Received exit signal. Shutting down daemon worker.")
            break

        try:
            success = process_single_subfolder(
                folder_name=folder_name,
                data_dir=data_dir,
                output_dir=output_dir,
                summarizer=summarizer,
                overwrite=overwrite,
            )
            if success:
                sys.stdout.write(f"[STATUS] COMPLETED {folder_name}\n")
            else:
                sys.stdout.write(f"[STATUS] SKIPPED {folder_name}\n")
        except Exception as err:
            logger.error(f"Error processing {folder_name}: {err}")
            sys.stdout.write(f"[STATUS] ERROR {folder_name} {err}\n")

        sys.stdout.flush()


def process_all_subfolders(
    data_dir: Path,
    output_dir: Path,
    summarizer: MultilingualWikiSummarizer,
    subfolder_names: Optional[List[str]] = None,
    overwrite: bool = False,
) -> None:
    """Iterate through assigned subfolders in data_dir, summarize wiki files, and save results."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {data_dir}")

    # identify subfolders: either explicit subset or all subdirectories.
    if subfolder_names:
        subfolders = [data_dir / name for name in subfolder_names if (data_dir / name).is_dir()]
    else:
        subfolders = sorted([d for d in data_dir.iterdir() if d.is_dir()])

    if not subfolders:
        logger.warning(f"No matching subfolders found inside {data_dir}")
        return

    logger.info(f"Processing {len(subfolders)} subfolders in {data_dir}. Starting summarization.")

    # monitorable progress bar using tqdm.
    progress_bar = tqdm(subfolders, desc="Summarizing entities", unit="folder", dynamic_ncols=True)

    success_count = 0
    skipped_count = 0

    for subfolder in progress_bar:
        folder_name = subfolder.name
        progress_bar.set_postfix({"current": folder_name})

        success = process_single_subfolder(
            folder_name=folder_name,
            data_dir=data_dir,
            output_dir=output_dir,
            summarizer=summarizer,
            overwrite=overwrite,
        )

        if success:
            success_count += 1
        else:
            skipped_count += 1

    logger.info(f"Summarization finished. Processed: {success_count}, Skipped: {skipped_count}.")


def setup_gpu() -> str:
    """Configure GPU selection using gpu_manager in the worker, otherwise standard CUDA."""
    if GPU_MANAGER_AVAILABLE:
        try:
            logger.info("Invoking gpu_manager to negotiate available GPU hardware.")
            gpu_manager.pick_gpu(verbosity=1, mode="auto", max_gpus=1)
            devices = gpu_manager.pick_gpu(mode="report", verbosity=0)
            if devices:
                return "cuda"
        except Exception as err:
            logger.warning(f"Could not use gpu_manager: {err}. Falling back to default CUDA detection.")

    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for the summarization worker script."""
    parser = argparse.ArgumentParser(
        description="Summarize multilingual entity wiki files using configuration from a JSON profile."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="qwen2.5-7b-instruct",
        help="Profile name defined in summarizer_configurations.json.",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run in interactive daemon mode, receiving folder names line-by-line via stdin.",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default="summarizer_configurations.json",
        help="Path to the JSON file containing profile configurations.",
    )
    return parser.parse_args()


def main() -> None:
    """Main execution function for batch or daemon summarization."""
    args = parse_arguments()
    config_path = Path(args.config_file)

    # resolve configuration parameters directly from the JSON profile.
    profile_cfg = load_profile_configuration(config_path, args.profile)
    logger.info(f"Loaded profile '{args.profile}' from {config_path}: {profile_cfg}")

    model_name = profile_cfg.get("model_name", "Qwen/Qwen2.5-7B-Instruct")
    data_dir = profile_cfg.get("data_dir", "textdata")
    output_dir = profile_cfg.get("output_dir", "summaries")
    load_in_4bit = profile_cfg.get("load_in_4bit", False)
    load_in_8bit = profile_cfg.get("load_in_8bit", False)
    max_input_chars = profile_cfg.get("max_input_chars_per_file", 12000)
    max_context_tokens = profile_cfg.get("max_context_tokens", 8192)
    max_new_tokens = profile_cfg.get("max_new_tokens", 1024)
    temperature = profile_cfg.get("temperature", 0.1)
    overwrite = profile_cfg.get("overwrite", False)
    trust_remote_code = profile_cfg.get("trust_remote_code", False)

    # detect and configure GPU hardware via gpu_manager within the worker process.
    device = setup_gpu()
    logger.info(f"Target execution device: {device}")

    # initialize summarizer model once.
    summarizer = MultilingualWikiSummarizer(
        model_name_or_path=model_name,
        profile_name=args.profile,
        device=device,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        trust_remote_code=trust_remote_code,
        max_input_chars_per_file=max_input_chars,
        max_context_tokens=max_context_tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    data_path = Path(data_dir)
    output_path = Path(output_dir)

    # branch into daemon mode or standalone batch mode.
    if args.daemon:
        run_daemon_mode(
            data_dir=data_path,
            output_dir=output_path,
            summarizer=summarizer,
            overwrite=overwrite,
        )
    else:
        process_all_subfolders(
            data_dir=data_path,
            output_dir=output_path,
            summarizer=summarizer,
            overwrite=overwrite,
        )


if __name__ == "__main__":
    main()
