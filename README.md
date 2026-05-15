# Agentic Multi-Provider EDA

Production-style, portfolio-ready **Agentic AI pipeline** that automates Exploratory Data Analysis from a CSV file.

The pipeline uses two agent roles:

1. **Coder Agent**: reads dataset schema and generates EDA Python code.
2. **Analyst Agent**: reads statistical summaries and returns data-science insights.

It also includes guardrails, fallback logic, configurable model provider (`ollama`, `openai`, `gemini`), tests, and a CLI.

## Features

- Provider/model selection via YAML config and CLI overrides
- Dataset schema extraction (without sending full raw data)
- Guardrails on generated code (AST checks + blocked modules/calls)
- Timeout-limited code execution
- Deterministic fallback EDA when LLM output is unsafe or fails
- Automated output artifacts:
  - `schema_info.json`
  - `generated_eda.py`
  - `summary_statistics.csv`
  - figures (`*.png`)
  - `insights.md`
  - `run_report.json`

## Project Structure

```text
MULTI AGENT EDA/
├─ config/
│  └─ default.yaml
├─ data/
│  └─ sample_sales.csv
├─ outputs/
│  └─ .gitkeep
├─ src/
│  └─ agentic_eda/
│     ├─ __init__.py
│     ├─ __main__.py
│     ├─ cli.py
│     ├─ config.py
│     ├─ guardrails.py
│     ├─ pipeline.py
│     ├─ prompts.py
│     └─ providers.py
├─ tests/
│  ├─ test_guardrails.py
│  └─ test_pipeline_offline.py
├─ .env.example
├─ .gitignore
├─ pyproject.toml
└─ requirements.txt
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Provider Setup

### Option A: Ollama (local, no paid API)

1. Install Ollama.
2. Pull a model:

```bash
ollama pull mistral
```

3. Keep default `config/default.yaml`:

```yaml
provider:
  name: "ollama"
  model: "mistral"
```

### Option B: OpenAI API

1. Set env variable:

```bash
set OPENAI_API_KEY=your_key_here
```

2. Update config:

```yaml
provider:
  name: "openai"
  model: "gpt-4o-mini"
```

### Option C: Gemini API

1. Set env variable:

```bash
set GOOGLE_API_KEY=your_key_here
```

2. Update config:

```yaml
provider:
  name: "gemini"
  model: "gemini-1.5-flash"
```

## Run

```bash
agentic-eda --dataset data/sample_sales.csv --config config/default.yaml --output-dir outputs/run_01
```

Or:

```bash
python -m agentic_eda --dataset data/sample_sales.csv --config config/default.yaml --output-dir outputs/run_01
```

## CLI Overrides

You can override provider/model without editing YAML:

```bash
agentic-eda --dataset data/sample_sales.csv --config config/default.yaml --output-dir outputs/openai_run --provider openai --model gpt-4o-mini
```

## Guardrails

Configured in `config/default.yaml`:

- max rows / columns
- max prompt size
- blocked modules and call tokens in generated code
- allowed import roots
- execution timeout
- max output files
- fallback behavior toggle

If generated code fails validation or execution, fallback EDA still produces core outputs.

## Testing

```bash
pytest -q
```

`tests/test_pipeline_offline.py` runs with a fake provider, so it works offline.

## Notes for Portfolio

- This repo is designed for reproducibility and practical guardrails, not only demo output.
- You can add datasets to `data/` and keep generated artifacts in dedicated run folders under `outputs/`.
- Keep API keys in environment variables only.
