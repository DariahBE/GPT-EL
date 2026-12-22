# GPT-EL

## What is GPT-EL:
GPT-EL is an end to end entity extraction and disambiguation framework that takes a raw text, extracts entities in the text and disambiguates the mentions by linking them to a knowledgebase.
GPT-EL is still undergoing active development and improvements.

## Installation & requirements:

### Prerequisites
- Python 3.10 or up.
- An LLM backend:
  - **Local inference:** a CUDA-capable GPU (4-bit and 8-bit quantization are supported via `--load_in_4bit` / `--load_in_8bit` to reduce VRAM usage).
  - **Cloud inference:** a Google AI Studio API key to run Gemini models without a local GPU. (experimental)

### Environment setup
1. Download the repository to your machine.
2. Create a virtual environment using Python's built-in `venv` module:

   ```
   python -m venv .venv
   ```

3. Activate the virtual environment:

   - **Linux / macOS:**

     ```
     source .venv/bin/activate
     ```

   - **Windows (PowerShell):**

     ```
     .\.venv\Scripts\Activate.ps1
     ```

4. Install the Python dependencies:

   ```
   pip install -r requirements.txt
   ```


### Configuration (`.env`)

Create a `.env` file in the project root (you can use `.env.example` as a template) and set the variables relevant to your workflow:

| Variable | Purpose | Required when |
| --- | --- | --- |
| `GEMINI_API_KEY` | Google AI Studio API key | Using Gemini models |
| `GEMINI_MODEL` | Default Gemini model (for example `gemini-2.5-flash`, `gemini-2.5-pro`) | Optional (defaults to `gemini-2.5-flash`) |
| `GEMINI_DAILY_REQUEST_LIMIT` | Optional daily quota target for the UI progress bar (default: `1500`) | Optional |
| `CONTACT_EMAIL` | Contact email inserted into the Wikimedia `User-Agent` header | Required for Wikidata MCP compliance |
| `HF_TOKEN` | Hugging Face read token for gated repositories (such as `meta-llama/*`) | Using gated Hugging Face models |
| `TRUST_REMOTE_CODE` | Allow custom Hugging Face models executing remote code (`true`/`false`) | Optional (default: `false`) |


## Framework overview
GPT-EL is an end-to-end entity disambiguation tool available in two flavors. 
- Self-grounded flavor
- Wikidata-grounded flavor

### Self-grounded: 
This variant of GPT-EL requires a preprocessing step where surface forms are collected and fact-dense knowledgebase files are produced. Any knowledgebase can be used as a a source to produce these files. With adequate pre-processing, it is possible to combine different knowledgbases. This approach is most beneficial for corpusses where there are many obscure references, that are not necessarily found in Wikidata.

#### Knowledgebase creation procedure.

1) Surface forms and target ID are collected in an `entities.json` file; the path to this file is later used inside the self-grounded version's UI. 
This entities.json file is a list of objects that has the following structure: 
```
    {
        "desc": "<Short description of the entity>", 
        "aliases": ["alias-1", "alias-2", "alias-3", ..., "alias-n"], 
        "freq": 5, 
        "entity_id": "<KB-ID>"
    }
```
- **desc**: a short description of the entity mentioned in the object
- **aliases**: a list of entity aliasses, multiple scripts are allowed, multilingual representations can help in the entity disambiguation process. 
- **freq**: frequency count of mentions in your collected sources, optional parameter. High frequency entities have more weight.
- **entity_id**: Stable identifier as used in the the knowledgebase of your choice, you can provide your own stabl identifier here. The ID should be alfanumerical and needs to be unique. 

2) Fact dense files: 
These are small, flat-text .txt-files that hold a fact-dense summary about the entity. A script is provided that summarizes documents in mutliple languages into a single summary file. As a source that summarizer takes wikipedia texts that are grouped togehter in one folder per entity; each folder name matches the entity_id value that's used in the entities.json file. The output of this script uses the same entity_id value to locate summarizer file. 

When rolling your own, the summarizer file needs to be flat text .txt file located in a dedicated folder with the modelname used to summarize and the entity_id. e.g. of a valid path: `GPT_EL\summaries\qwen2.5-7b-instruct-default\Q1234\summary.txt`

### Wikidata based version: 
this version does not rely on a self-contained knowledgebase and instead uses wikidata (default endpoint: `https://wd-mcp.wmcloud.org/mcp/`) to match surface forms and disambiguate entities.

Key functionality of the MCP-enabled version:

- **Three MCP operation modes (`--mcp_mode`):**
  - `agentic` (default): autonomous tool-calling loop (function calling for Gemini; ReAct tool loop for local Hugging Face models) using `search_items`, `search_properties`, `get_statements`, `get_instance_and_subclass_hierarchy`, and `execute_sparql`.
  - `guided`: context-aware candidate search followed by single-pass LLM disambiguation for higher throughput.
  - `hybrid`: guided candidate retrieval with selective agentic verification.
- **Automated SPARQL graph verification:** checks relational triples between candidate entities and co-occurring mentions in the same document.
- **Document-level coreference clustering (`--clustering_mode`):** groups surface variants referring to the same entity across a document (`hybrid`, `llm_coref`, or `none`). Clustering is an experimental feature and may undergo changes in future releases. 
- **Local SQLite caching:** caches searches, claims, and MCP responses in `.cache/wikidata_mcp_cache.sqlite` (purgeable through the UI or with `--clear_cache`).

Set `CONTACT_EMAIL` in `.env` (or pass `--contact_email`) so requests include a compliant Wikimedia `User-Agent` header. This is required by the wikidata foundation. 

## GPT-EL Input/Output:
### Example

Input (pre-tagged):

```text
In <START>Athens<END>, <START>Plato<END> founded the <START>Academy<END>.
```
Non tagged input can be used as well. GPT-EL can recursively scan a folder for (un)tagged flat text files or BIO-files and pick the appropriate action. Untagged texts need to be preprocessed by an NER-stage before going the the NEL-stage. 

Output (`embedded`):

```text
In <START KB_ID=Q1524>Athens<END>, <START KB_ID=Q859>Plato<END> founded the <START KB_ID=Q193093>Academy<END>.
```
