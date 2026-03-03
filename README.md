# vLLM Qwen2.5 Inference Guide (RunPod Edition)

A stable setup for running **Qwen2.5-1.5B-Instruct** using vLLM on a RunPod GPU instance, including fixes for common memory leaks and process crashes.

---

## 1. Environment Setup

### Prerequisites

- Python 3.10 or 3.11
- CUDA-compatible GPU (RunPod instance)
- `pip` and `venv` available in your Python install

### Create and Activate a Virtual Environment

```bash
# Create the virtual environment
python -m venv vllm

# Activate it (run this every time you open a new terminal)
source vllm/bin/activate

# Confirm the venv is active — you should see (venv) in your prompt
which python
```

### Install vLLM and Dependencies

```bash
# Upgrade pip first to avoid resolver issues
pip install --upgrade pip

# Install vLLM and required packages
pip install vllm==0.16.0 anthropic openai psmisc
```

> **Note:** vLLM installs PyTorch and CUDA libraries automatically. The first install may take several minutes.

### Deactivate When Done

```bash
deactivate
```

---

## 2. Critical Memory Cleanup (Before Running)

vLLM's V1 engine can leave zombie processes that lock GPU VRAM. If `nvidia-smi` shows memory in use but no active processes, run:

```bash
# Kill any hidden python/vllm processes
pkill -9 python

# Fix the common 'invalid distribution ~orch' pip warning
rm -rf /usr/local/lib/python3.11/dist-packages/~orch*
```

> **If memory is still locked** (e.g. 14 GB used, 0 processes shown), you must restart the Pod from the RunPod Web Dashboard.

---

## 3. Running Inference

### Option A: Offline Script (Best for Testing)

Use `VLLM_USE_V1=0` to avoid the `EngineCore_DP0 died unexpectedly` error.

```python
import os
os.environ["VLLM_USE_V1"] = "0"  # Force stable V0 engine

from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    gpu_memory_utilization=0.7,  # Leave headroom for compilation
    max_model_len=2048,
    enforce_eager=True,          # Faster startup, skips CUDA graph capture
)

sampling_params = SamplingParams(temperature=0.7, max_tokens=100)
outputs = llm.generate(["Explain PagedAttention in one sentence."], sampling_params)

print(outputs[0].outputs[0].text)
os._exit(0)  # Force clean exit to prevent zombie processes
```

### Option B: OpenAI-Compatible Server (Production)

Recommended for production — avoids reloading the model on each request.

**Terminal 1 — Start the server:**

```bash
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --gpu-memory-utilization 0.8 \
    --max-model-len 2048
```

**Terminal 2 — Send a request:**

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")

completion = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(completion.choices[0].message.content)
```

---

## 4. External AI Tools (Optional)

### Claude Code CLI

Requires Node.js installed **system-wide** (not inside the venv).

```bash
# Install Node.js
apt-get update && apt-get install -y nodejs npm

# Install the Claude Code CLI globally
npm install -g @anthropic-ai/claude-code

# Launch
claude
```

### Claude Python SDK

Install inside your active venv:

```bash
pip install anthropic
```
