# Salenie — Sales Call Intelligence Model

> Fine-tuned **Microsoft Phi-4-mini-instruct** (3.8B) for automated extraction of structured sales intelligence from raw call transcripts.

[![Model on Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Mike--Benis%2FSalenie--Phi4--v1-blue)](https://huggingface.co/Mike-Benis/Salenie-Phi4-v1)

---

## Table of Contents

- [Overview](#overview)
- [Model on Hugging Face](#model-on-hugging-face)
- [Model Architecture](#model-architecture)
- [Output Schema](#output-schema)
- [Requirements & Environment Setup](#requirements--environment-setup)
- [Quickstart: Inference](#quickstart-inference)
- [Advanced Usage](#advanced-usage)
- [Training Details](#training-details)
- [Project Structure](#project-structure)

---

## Overview

Salenie takes an unstructured sales call transcript and returns a richly structured JSON payload containing deal summaries, qualification metrics, sentiment signals, and recommended next steps — ready for CRM ingestion or sales analytics pipelines.

| Property | Detail |
|---|---|
| **HF Model** | [`Mike-Benis/Salenie-Phi4-v1`](https://huggingface.co/Mike-Benis/Salenie-Phi4-v1) |
| **Base Model** | `microsoft/Phi-4-mini-instruct` (3.8B params) |
| **Fine-tuning Method** | LoRA (PEFT) + 4-bit NF4 quantization |
| **Training Examples** | 300 labeled sales call transcripts |
| **Task** | Multi-field structured extraction (JSON output) |
| **Target Hardware** | 15 GB VRAM GPU (e.g., T4, A10G, RTX 3090) |

---

## Model on Hugging Face

The production-merged model is publicly available on the Hugging Face Hub:

**[`Mike-Benis/Salenie-Phi4-v1`](https://huggingface.co/Mike-Benis/Salenie-Phi4-v1)**

You can load it directly without cloning this repository — see the [Quickstart](#quickstart-inference) section below.

```bash
# Optional: pre-download to local cache
huggingface-cli download Mike-Benis/Salenie-Phi4-v1
```

---

## Model Architecture

### Base Model

[`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) — a 3.8B instruction-tuned language model with strong reasoning capabilities in a compact footprint.

### Fine-Tuning: LoRA (Low-Rank Adaptation)

Only a small set of adapter weights are trained on top of the frozen base model, keeping memory usage minimal and training fast.

| LoRA Parameter | Value |
|---|---|
| Rank (`r`) | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Target Modules | `qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj` |
| Bias | none |

### Quantization

4-bit NF4 quantization via `bitsandbytes` with double quantization enabled, reducing VRAM consumption to fit on a single consumer GPU.

---

## Output Schema

The model always returns a single JSON object:

```json
{
  "summary": "High-level narrative of the deal",
  "deal_metadata": {
    "company_name": "Acme Corp",
    "industry": "Manufacturing",
    "deal_size_estimate": "$30K–$50K"
  },
  "qualification_metrics": {
    "budget_status": "Confirmed",
    "decision_maker_present": true,
    "timeline": "Q3 2025",
    "pain_points": ["manual reporting", "CRM data silos"]
  },
  "sentiment_analysis": {
    "lead_score": 8,
    "objections": ["pricing concerns", "implementation timeline"],
    "competitor_mentions": ["HubSpot", "Microsoft Dynamics"]
  },
  "next_steps": {
    "recommended_actions": ["Send pricing proposal", "Schedule technical demo"],
    "forecast_category": "Commit"
  }
}
```

---

## Requirements & Environment Setup

### Prerequisites

- Python **3.10+**
- CUDA-capable GPU with **≥ 15 GB VRAM** (or Google Colab Pro with T4/A100)
- `pip` 23+

### 1 — Create a Virtual Environment

```bash
# Create the venv
python -m venv .venv

# Activate — Linux / macOS
source .venv/bin/activate

# Activate — Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate — Windows (CMD)
.venv\Scripts\activate.bat
```

### 2 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### `requirements.txt`

```text
huggingface_hub
transformers==4.53.3
trl==0.20.0
peft
bitsandbytes
accelerate
datasets<4.0
torch
```

| Package | Purpose |
|---|---|
| `transformers==4.53.3` | Model loading, tokenization, generation |
| `trl==0.20.0` | `SFTTrainer` for supervised fine-tuning |
| `peft` | LoRA adapter creation and loading |
| `bitsandbytes` | 4-bit NF4 quantization |
| `accelerate` | Device mapping and multi-GPU support |
| `datasets<4.0` | JSONL dataset loading |
| `torch` | Core deep learning runtime |
| `huggingface_hub` | Model push/pull from the Hub |

> **Note:** `transformers==4.53.3` and `trl==0.20.0` are pinned — mismatched versions may break the SFT training loop or the Phi chat template.

---

## Quickstart: Inference

### Load from Hugging Face Hub (Recommended)

The merged production model is hosted at [`Mike-Benis/Salenie-Phi4-v1`](https://huggingface.co/Mike-Benis/Salenie-Phi4-v1). Load it directly — no local clone required.

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

HF_MODEL = "Mike-Benis/Salenie-Phi4-v1"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    HF_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)
model.eval()
```

### Load from Local Path (Offline / Self-Hosted)

If you have downloaded the model locally or trained your own adapter:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch

BASE_MODEL   = "microsoft/Phi-4-mini-instruct"
ADAPTER_PATH = "./phi-sales-adapter"   # local LoRA adapter path

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()
```

### Run Inference

```python
import json

def analyze_transcript(transcript: str) -> dict:
    instruction = (
        "Analyze the following raw sales call transcript and extract structured "
        "intelligence. Return a single valid JSON object matching the Salenie schema."
    )

    prompt = (
        f"<|user|>\n{instruction}\n\nTranscript:{transcript}<|end|>\n<|assistant|>\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    tokenizer.pad_token = tokenizer.eos_token

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )

    return json.loads(generated.strip())


# --- Example usage ---
transcript = """
Speaker 1: Hi Sarah, thanks for taking the time today.
Speaker 2: Of course! We've been looking at CRM solutions for a while.
Speaker 1: What's your current setup?
Speaker 2: We're on spreadsheets. It's becoming a nightmare with 12 reps.
Speaker 1: Got it. Budget-wise, what range are you working with?
Speaker 2: We've got around $40K approved for this quarter.
"""

result = analyze_transcript(transcript)
print(json.dumps(result, indent=2))
```

**Expected output:**

```json
{
  "summary": "Discovery call with Sarah from an unnamed company. Team of 12 reps currently on spreadsheets. $40K budget confirmed for Q this quarter.",
  "deal_metadata": {
    "company_name": "Unknown",
    "industry": "Unknown",
    "deal_size_estimate": "$40K"
  },
  "qualification_metrics": {
    "budget_status": "Confirmed",
    "decision_maker_present": true,
    "timeline": "This quarter",
    "pain_points": ["spreadsheet-based CRM", "scaling with 12 reps"]
  },
  "sentiment_analysis": {
    "lead_score": 7,
    "objections": [],
    "competitor_mentions": []
  },
  "next_steps": {
    "recommended_actions": ["Send proposal", "Schedule product demo"],
    "forecast_category": "Pipeline"
  }
}
```

---

## Advanced Usage

### Batch Inference

```python
transcripts = [transcript_1, transcript_2, transcript_3]

results = [analyze_transcript(t) for t in transcripts]

for i, r in enumerate(results):
    print(f"--- Call {i+1} | Lead Score: {r['sentiment_analysis']['lead_score']} ---")
    print(f"Summary: {r['summary']}\n")
```

### Extracting a Single Field

If you only need one field (e.g., `lead_score`), run full inference and pluck the key — the model's JSON output is always complete.

```python
result = analyze_transcript(transcript)
lead_score   = result["sentiment_analysis"]["lead_score"]
next_actions = result["next_steps"]["recommended_actions"]
objections   = result["sentiment_analysis"]["objections"]
```

### Error Handling

The model targets strict JSON output (`temperature=0.1`), but for production use, wrap the parse step:

```python
import json, re

def safe_parse(raw: str) -> dict | None:
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group())
        return None
```

---

## Training Details

### Dataset

`data/sales_finetuning_with_summary.jsonl` — 300 hand-labeled sales call examples.

Each record:
```json
{
  "instruction": "Analyze the following raw transcript...",
  "input": "Speaker 1: ...\nSpeaker 2: ...",
  "output": "{\"summary\": \"...\", ...}"
}
```

### Prompt Template (Phi-4 Chat Format)

```
<|user|>
{instruction}

Transcript:{input}<|end|>
<|assistant|>
{output}<|end|>
```

### Training Hyperparameters

| Parameter | Value |
|---|---|
| Max steps | 150 |
| Per-device batch size | 1 |
| Gradient accumulation | 8 (effective batch = 8) |
| Learning rate | 2e-4 |
| LR scheduler | Cosine |
| Precision | FP16 |
| Gradient checkpointing | Enabled |
| Max sequence length | 1024 tokens |

### Merging the Adapter (One-Time, for Production)

After training, merge the LoRA weights into the base model to remove the PEFT dependency:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, gc

base = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-4-mini-instruct",
    torch_dtype=torch.float16,
    device_map="cpu",
)
model = PeftModel.from_pretrained(base, "./phi-sales-adapter")
merged = model.merge_and_unload()

merged.save_pretrained("./phi-sales-production")
AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct").save_pretrained(
    "./phi-sales-production"
)

del merged, model, base
gc.collect()
```

---

## Project Structure

```
salenie_model_training/
├── README.md
├── requirements.txt
├── data/
│   └── sales_finetuning_with_summary.jsonl   # 300 training examples
└── notebooks/
    └── salanie_model_training.ipynb           # Full training + inference notebook
```

**Generated artifacts** (after training):

```
phi-sales-adapter/        # LoRA adapter weights (lightweight, ~50 MB)
phi-sales-extraction/     # Training checkpoint
phi-sales-production/     # Merged model (full weights, ready to deploy)
```

---

## License

This project uses `microsoft/Phi-4-mini-instruct` as its base model, subject to the [Microsoft Research License](https://huggingface.co/microsoft/Phi-4-mini-instruct). Ensure your use case complies with that license before deploying commercially.
