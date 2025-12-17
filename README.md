# DISCIPL: Distributional Constraints by Inference Programming with Language Models

A self-steering LM framework where a **Planner LM** (Gemini 2.5 Flash) generates task-specific inference programs executed by **Follower LMs** (Gemma-3) via Sequential Monte Carlo (SMC) inference.

## Overview

DISCIPL enables constrained text generation by:
1. **Planner** generates a Python inference program based on task description
2. **Follower** executes the program using SMC with multiple particles
3. **SMC Engine** resamples particles based on weights to satisfy constraints

```
┌─────────────────────────────────────────────────────────────────┐
│                     DISCIPL(task, N, R)                         │
├─────────────────────────────────────────────────────────────────┤
│  Task Description                                               │
│         │                                                       │
│         ▼                                                       │
│  ┌────────────────────────────────────────┐                     │
│  │         PLANNER (Gemini 2.5 Flash)     │                     │
│  │  Generates Python inference program    │                     │
│  └────────────────────────────────────────┘                     │
│                    │                                            │
│                    ▼                                            │
│  ┌────────────────────────────────────────┐                     │
│  │      SMC ENGINE (N particles)          │                     │
│  │  ┌──────────────────────────────────┐  │                     │
│  │  │   FOLLOWER LM (Gemma-3)          │  │                     │
│  │  │   Executes inference program     │  │                     │
│  │  └──────────────────────────────────┘  │                     │
│  │  Resample based on weights             │                     │
│  └────────────────────────────────────────┘                     │
│                    │                                            │
│                    ▼                                            │
│  Constrained Output                                             │
└─────────────────────────────────────────────────────────────────┘
```

## Features

- **Gemini 2.5 Flash Planner**: Generates inference programs with error feedback loop
- **Gemma-3 Follower**: Lightweight multilingual model for Telugu and other languages
- **SMC Inference**: Particle-based inference with ESS-based resampling
- **Telugu Support**: Built-in word boundary detection for Telugu script

---

## Prerequisites

- **Python**: 3.10 or higher
- **CUDA**: GPU recommended for Gemma model (CPU fallback available)
- **Google API Key**: For Gemini 2.5 Flash access

### Hardware Requirements

| Configuration | GPU Memory | Notes |
|--------------|------------|-------|
| Gemma-3-1B | ~4 GB | Recommended for testing |
| Gemma-3-2B | ~6 GB | Better quality |
| CPU Only | 8+ GB RAM | Slower, but works |

---

## Installation

### 1. Clone and Navigate

```bash
cd /home/samvaran/tta_workspace/self_steering_model
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

### 3. Install the Package

```bash
# Install in editable mode
pip install -e .

# Or with development dependencies
pip install -e ".[dev]"
```

### 4. Install PyTorch (if not already installed)

Choose the appropriate command for your system:

```bash
# CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121

# CPU only
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## Configuration

### Set Up Google API Key

The Gemini Planner requires a Google API key. Get one from [Google AI Studio](https://aistudio.google.com/app/apikey).

```bash
# Option 1: Environment variable (recommended)
export GOOGLE_API_KEY="your-api-key-here"

# Option 2: Add to ~/.bashrc or ~/.zshrc for persistence
echo 'export GOOGLE_API_KEY="your-api-key-here"' >> ~/.bashrc
source ~/.bashrc
```

### Verify Installation

```bash
python -c "import discipl; print(f'DISCIPL v{discipl.__version__} installed successfully!')"
```

---

## Quick Start

### Run the Telugu 5-Word Demo

```bash
python examples/telugu_5words.py
```

### Expected Output

```
============================================================
DISCIPL Telugu: Gemini 2.5 Flash Planner + Gemma-3 Follower
============================================================
Loading google/gemma-3-1b-it...
Model loaded on cuda:0!

Task: Generate a grammatically correct Telugu sentence with exactly 5 words.
============================================================

==================================================
Attempt 1: Generated Program
==================================================
class InferenceModel(BaseInferenceModel):
    def __init__(self, context, max_tokens=128):
        super().__init__(context, max_tokens)
        self.target_words = 5
        self.word_count = 0

    async def step(self):
        word = await self.next_telugu_word()
        self.word_count += 1

        if self.word_count >= self.target_words:
            await self.end()

    def check(self, text: str) -> bool:
        words = text.strip().split()
        return len(words) == self.target_words

============================================================
RESULT
============================================================
Telugu: నేను రోజూ పుస్తకాలు చదువుతాను అని
Words: ['నేను', 'రోజూ', 'పుస్తకాలు', 'చదువుతాను', 'అని']
Word count: 5
Success: True
SUCCESS: Exactly 5 words!
```

---

## Usage

### Basic Usage

```python
import asyncio
from discipl.models.planner.gemini import GeminiPlanner
from discipl.models.follower.gemma import GemmaFollowerBackend
from discipl.inference.smc import SMCInference
from discipl.models.follower.context import LMContext
from discipl.core.base_model import BaseInferenceModel

async def main():
    # Initialize components
    planner = GeminiPlanner(model="gemini-2.5-pro-preview-06-05")
    follower = GemmaFollowerBackend(model_name="google/gemma-3-1b-it")
    smc = SMCInference(n_particles=8)

    # Generate inference program
    task = "Generate a sentence with exactly 3 words."
    code = planner.generate_program(task)
    print(f"Generated code:\n{code}")

    # Compile and run
    namespace = {"BaseInferenceModel": BaseInferenceModel}
    exec(code, namespace)

    # Find the generated class
    model_class = None
    for obj in namespace.values():
        if isinstance(obj, type) and issubclass(obj, BaseInferenceModel) and obj is not BaseInferenceModel:
            model_class = obj
            break

    # Run SMC inference
    result, weight = await smc.run(
        model_class=model_class,
        backend=follower,
        prompt="Write a short sentence:\n"
    )
    print(f"Result: {result}")

asyncio.run(main())
```

### Custom Inference Program

You can also write inference programs directly without the planner:

```python
from discipl.core.base_model import BaseInferenceModel

class CustomModel(BaseInferenceModel):
    def __init__(self, context, max_tokens=128):
        super().__init__(context, max_tokens)
        self.word_count = 0
        self.target_words = 5

    async def step(self):
        # Generate one word at a time
        word = await self.next_telugu_word()
        self.word_count += 1

        # Apply constraint: stop at target words
        if self.word_count >= self.target_words:
            await self.end()

    def check(self, text: str) -> bool:
        # Verify the constraint was satisfied
        return len(text.strip().split()) == self.target_words
```

---

## Project Structure

```
self_steering_model/
├── pyproject.toml                 # Project configuration
├── README.md                      # This file
├── examples/
│   └── telugu_5words.py           # Telugu demo script
├── src/
│   └── discipl/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   └── base_model.py      # BaseInferenceModel
│       ├── models/
│       │   ├── __init__.py
│       │   ├── planner/
│       │   │   ├── __init__.py
│       │   │   └── gemini.py      # GeminiPlanner
│       │   └── follower/
│       │       ├── __init__.py
│       │       ├── context.py     # LMContext
│       │       └── gemma.py       # GemmaFollowerBackend
│       ├── inference/
│       │   ├── __init__.py
│       │   └── smc.py             # SMCInference
│       └── tasks/
│           └── __init__.py
└── tests/
```

---

## API Reference

### BaseInferenceModel

Base class for inference programs. Key methods:

| Method | Description |
|--------|-------------|
| `async step()` | Single generation step (must implement) |
| `check(text) -> bool` | Validate constraints (override) |
| `async sample() -> str` | Sample next token |
| `async next_token() -> str` | Alias for `sample()` |
| `async next_telugu_word() -> str` | Sample until word boundary |
| `async observe(text)` | Force text, update weight |
| `condition(predicate)` | Hard constraint (weight=0 if False) |
| `async end()` | Mark generation complete |

### GeminiPlanner

```python
planner = GeminiPlanner(
    model="gemini-2.5-flash",              # Model ID
    temperature=0.7,                        # Sampling temperature
    max_output_tokens=2048                  # Max tokens in program
)

code = planner.generate_program(
    task_description="Generate a haiku",
    previous_error=None  # Optional: error from last attempt
)
```

### GemmaFollowerBackend

```python
follower = GemmaFollowerBackend(
    model_name="google/gemma-3-1b-it",  # HuggingFace model ID
    device=None,                         # Auto-detect (cuda/cpu)
    torch_dtype=torch.bfloat16          # Model precision
)
```

### SMCInference

```python
smc = SMCInference(
    n_particles=16,      # Number of parallel particles
    ess_threshold=0.5,   # Resample when ESS < threshold * N
    max_steps=100        # Maximum generation steps
)

result, weight = await smc.run(
    model_class=InferenceModel,
    backend=follower,
    prompt="Your prompt here"
)
```

---

## Troubleshooting

### Common Issues

#### 1. `GOOGLE_API_KEY not set`

```
google.api_core.exceptions.DefaultCredentialsError
```

**Solution**: Set your API key:
```bash
export GOOGLE_API_KEY="your-key-here"
```

#### 2. `CUDA out of memory`

```
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**Solutions**:
- Use a smaller model: `google/gemma-3-1b-it` instead of `2b`
- Reduce particles: `SMCInference(n_particles=4)`
- Use CPU: `GemmaFollowerBackend(device="cpu")`

#### 3. `Model not found`

```
OSError: google/gemma-3-1b-it is not a local folder
```

**Solution**: Accept the model license on HuggingFace and login:
```bash
pip install huggingface_hub
huggingface-cli login
```

#### 4. `No module named 'discipl'`

**Solution**: Install the package:
```bash
pip install -e .
```

### Debug Mode

Enable verbose logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

---

## Configuration Options

### Alternative Models

#### Planner Alternatives

```python
# GPT-4o (requires openai package)
# pip install openai
# export OPENAI_API_KEY="your-key"
# (OpenAI planner not yet implemented - coming soon)
```

#### Follower Alternatives

```python
# Gemma 2B (better quality, more memory)
follower = GemmaFollowerBackend(model_name="google/gemma-3-2b-it")

# Other multilingual models (may require code changes)
# - "meta-llama/Llama-3.2-1B-Instruct"
# - "Qwen/Qwen2.5-1.5B-Instruct"
```

### SMC Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_particles` | 16 | More particles = better coverage, more compute |
| `ess_threshold` | 0.5 | Lower = less resampling, faster but less diverse |
| `max_steps` | 100 | Safety limit for generation length |

---

## References

- [DISCIPL Paper](https://arxiv.org/abs/2504.07081) - Original research paper
- [LLAMPPL](https://github.com/probcomp/llamppl) - Probabilistic programming for LMs
- [Gemini API](https://ai.google.dev/docs) - Google AI documentation
- [Gemma Models](https://huggingface.co/google/gemma-3-1b-it) - HuggingFace model cards

---

## License

MIT License - See LICENSE file for details.
