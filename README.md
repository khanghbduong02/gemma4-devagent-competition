# Gemma 4 Developer Agent Competition — Submission

Post-trained Gemma 4 agent for autonomous software engineering (repo
navigation, bug fixing, patch generation), built for the
[Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent).

## Repo layout

```
gemma4-agent/
├── data/                # Competition dataset — gitignored, fetched separately
├── models/               # Base model weights — gitignored, fetched via scripts/
│   └── gemma-4-other-gemma-4-31b-it-qat-w4a16-ct-v2/
├── scratch/              # Local-only experiments/notebooks/logs — gitignored
├── scripts/
│   ├── download_model.sh
│   ├── download_model.bat
│   └── package_submission.sh
├── agent.yaml             # Root agent config (required at submission root)
├── eval_config.yaml
├── configs/
│   └── sampling.yaml
├── prompts/
│   ├── system.md
│   └── analyzer.md
├── sub_agents/
│   └── code_analyzer.yaml
├── adapters/              # LoRA weights — gitignored, see notes below
│   ├── main_lora/
│   └── tool_lora/
├── skills/
│   └── repo_navigation/
│       ├── SKILL.md
│       ├── scripts/
│       └── resources/
├── training/              # SFT / RL scripts, trajectory collection
├── eval/                  # Local harness mock + test scripts
└── docs/                  # Design notes, paper track draft
```

## Setup

### 1. Get the base model

The competition requires `gemma-4-31b-it-qat-w4a16-ct` for every agent and
subagent. Download it from Kaggle:

https://www.kaggle.com/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct

**macOS/Linux:**
```bash
./scripts/download_model.sh
```

**Windows:**
```bat
scripts\download_model.bat
```

Both default to `models/gemma-4-other-gemma-4-31b-it-qat-w4a16-ct-v2/`
relative to the repo root; pass a different path as the first argument to
override.

Expected contents (~23 GB total, mostly the single safetensors shard):
```
chat_template.jinja
config.json
generation_config.json
model.safetensors      (23.3 GB)
processor_config.json
README.md
tokenizer.json
tokenizer_config.json
```

Set `GEMMA4_MODEL_PATH` (or edit `configs/model.yaml`) to point at wherever
you extracted it.

### 2. Get the competition dataset

Extract the Kaggle competition dataset into `data/` at the repo root. See
`data/HARNESS_README.md` for the harness/tool spec once extracted.

### 3. Install dependencies

```bash
pip install -r requirements.txt --break-system-packages
```

### 4. Run the local eval harness

```bash
python eval/run_local_eval.py --model-path models/gemma-4-other-gemma-4-31b-it-qat-w4a16-ct-v2
```

## Packaging a submission

```bash
./scripts/package_submission.sh
```

Produces `submission.zip` at the repo root with `agent.yaml` at its root,
per the competition's required structure. LoRA adapter weights
(`adapters/**/*.safetensors`) are excluded from git but included in the zip.

## What's versioned vs. not

| Content | In git? |
|---|---|
| `agent.yaml`, prompts, skills, subagent configs | Yes |
| Training / eval code, `scripts/` | Yes |
| LoRA adapter weights (`.safetensors`) | No — gitignored; use Git LFS if you want them versioned |
| Base model weights (`models/`) | No — fetched via `scripts/download_model.*` |
| Competition dataset (`data/`) | No — fetched separately from Kaggle |
| `scratch/` | No — local experiments only |

## Competition details

- **Entry deadline:** November 25, 2026
- **Final submission deadline:** December 2, 2026
- **Optional paper track deadline:** November 12, 2026
- Citation: Markowitz et al., *Google – The Gemma 4 Developer Agent Competition*, Kaggle, 2026.