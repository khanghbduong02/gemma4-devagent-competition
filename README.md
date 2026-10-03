# Gemma 4 Developer Agent Competition — Submission

Post-trained Gemma 4 agent for autonomous software engineering (repo
navigation, bug fixing, patch generation), built for the
[Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent).

This repo contains only the **submission-shaped** agent config, prompts,
skills, and supporting scripts. It does not contain the model weights,
competition dataset, or the `swegemma`/`adk-submission`/`adk-eval-core`
harness packages — see below for where those live.

## Workspace layout

This repo is designed to be cloned anywhere; scripts resolve paths relative
to the repo location, expecting a sibling `gemma4-workspace/` folder for
large, non-versioned assets:

```
<parent-folder>/
├── gemma4-workspace/              # NOT a git repo — shared, large assets
│   ├── models/
│   │   └── gemma-4-other-gemma-4-31b-it-qat-w4a16-ct-v2/
│   ├── data/
│   │   └── gemma-4-developer-agent/   # competition dataset (tasks, graphs, snapshots, wheels)
│   └── scratch/
└── gemma4-devagent-competition/   # <- this repo
    ├── submission/                 # exact contents of submission.zip
    │   ├── agent.yaml
    │   ├── eval_config.yaml
    │   ├── configs/sampling.yaml
    │   ├── prompts/{system.md, analyzer.md}
    │   ├── sub_agents/code_analyzer.yaml
    │   ├── adapters/{main_lora, tool_lora}/   # gitignored .safetensors
    │   └── skills/repo_navigation/
    ├── training/                   # SFT / RL scripts (not part of the zip)
    ├── eval/                       # local eval helper scripts (not part of the zip)
    ├── notebooks/                  # exported Kaggle notebooks
    ├── docs/
    └── scripts/
        ├── download_model.sh
        ├── download_model.ps1
        └── package_submission.py
```

## Setup

### 1. Get the base model

```bash
./scripts/download_model.sh
```
```powershell
.\scripts\download_model.ps1
```
Both default to `../gemma4-workspace/models/gemma-4-other-gemma-4-31b-it-qat-w4a16-ct-v2`
relative to wherever this repo is cloned. Pass a path as the first argument
to override.

### 2. Get the competition dataset

Extract the Kaggle competition dataset into
`../gemma4-workspace/data/gemma-4-developer-agent/`. This includes
`HARNESS_README.md`, `tasks.jsonl`, `sample_submission/`, `graphs/`,
`embeddings/`, `snapshots/`, and `wheels/` (offline sandbox dependency cache).

### 3. Package a submission locally (structural check only)

```bash
python scripts/package_submission.py
```
Validates `submission/` against the competition's root-config, extension,
and 3 GiB size rules, then produces `submission.zip`. This does **not**
run the actual harness — it's a fast local sanity check before you go to
Kaggle for a real evaluation run.

### 4. Real evaluation — Kaggle Notebook only

The `swegemma` / `adk-submission` / `adk-eval-core` packages, along with
the vLLM-servable model instance, are only available inside a Kaggle
Notebook with the competition's wheelhouse dataset and model instance
attached (air-gapped, `nvidiaL4` accelerator, Python 3.12.13). This cannot
be replicated locally on Windows.

Use `notebooks/gemma-4-developer-agent-khang-duong.ipynb` — a fork of the
official
[Getting Started notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent)
whose copy cell unpacks the `bokhangnghunh/gemma4-devagent-submission`
dataset into `/kaggle/working/submission`, instead of using the notebook's
built-in `sample_submission` copy. That dataset *is* `submission/` here, so
the run only sees what was uploaded — see step 5.

**Notebook setup checklist:**
- Attach: competition data, `gemma-4-developer-agent-wheelhouse` dataset, the Gemma 4 model instance
- Add a `GITHUB_TOKEN` Kaggle Secret if this repo is private
- Set `AGENT_DIR = Path('/kaggle/working/submission')` (the copy cell puts
  the dataset there)
- **Do not** run the leftover `sample_submission` copy/overwrite cell from
  the original starter notebook — it will overwrite `AGENT_DIR` and crash.
  Delete or skip that cell entirely.
- After editing a file in `notebooks/cells/`, re-paste it into the notebook
  cell named in its header, then Save & Run All.

### 5. Upload the submission dataset (only when `submission/` changes)

The notebook reads the agent from the `bokhangnghunh/gemma4-devagent-submission`
dataset, so prompt or config edits do nothing until a new dataset version is
uploaded. Use exactly this form; `--dir-mode zip` is required:

```bash
kaggle datasets version -p submission --dir-mode zip -m "iteration 6: thinking on, loop-breaker rules, 4-min cap"
```

The message names the iteration and its headline changes, the same shape as the
commit subject. `verify_prompts.py` asserts the new markers, so a stale version
fails at the verification cell instead of silently re-running the old prompts.

## What's versioned vs. not

| Content | In git? |
|---|---|
| `submission/` (agent.yaml, prompts, skills, subagent configs) | Yes |
| `training/`, `eval/`, `scripts/` | Yes |
| LoRA adapter weights (`.safetensors`) | No — gitignored; use Git LFS if you want them versioned |
| Base model weights | No — fetched via `scripts/download_model.*` into `gemma4-workspace/` |
| Competition dataset | No — fetched separately from Kaggle into `gemma4-workspace/` |

## Competition details

- **Entry deadline:** November 25, 2026
- **Final submission deadline:** December 2, 2026
- **Optional paper track deadline:** November 12, 2026
- Model: `gemma-4-31b-it-qat-w4a16-ct` (required for all agents/subagents)
- Sandbox mode confirmed working in the reference notebook: `subprocess`
  (not `docker`)
- Citation: Markowitz et al., *Google – The Gemma 4 Developer Agent Competition*, Kaggle, 2026.