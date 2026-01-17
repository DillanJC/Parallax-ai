# Parallax AI

A multi-model AI orchestration pipeline that chains different LLM providers together for collaborative analysis.

## Philosophy

**Use frontier models preferably** - this pipeline works best with the most capable models from each provider. The multi-model approach helps surface insights that single-model queries might miss.

**Create your own model order** - consider which models should contribute first. One approach: weaker models first to prevent anchoring bias. But experiment to find what works for your use case.

**Create your own roles** - assign each model a role that plays to its strengths. Examples: explorer, analyst, synthesizer, critic, auditor. The prompts are fully customizable.

**Jury vote system** - optionally have all models vote on whether the question is resolved. Unanimous agreement concludes the discussion.

## Example Pipeline Flow

```
Model A (role: exploration)
    ↓
Model B (role: structured analysis)
    ↓
Model C (role: synthesis)
    ↓
Model D (role: critique/audit)
    ↓
Model C (role: final synthesis)
    ↓
[Optional] Jury Vote (all models)
```

Customize the order, models, and roles to suit your needs.

## Setup

1. Clone the repo
2. Copy `.env.example` to `.env` and add your API keys:
   ```
   ANTHROPIC_API_KEY=your-key-here
   OPENAI_API_KEY=your-key-here
   GOOGLE_API_KEY=your-key-here
   XAI_API_KEY=your-key-here
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Run a query:
```bash
python parallax_compare.py "Your question here" -c E -v --show-outputs
```

### Run with jury vote:
```python
from parallax_compare import ParallaxCompare

pipeline = ParallaxCompare()
run = pipeline.run_config_e_with_jury("Your question", verbose=True, max_rounds=2)

print(f"Verdict: {run.jury_verdict.verdict}")
print(f"Votes: {run.jury_verdict.summary()}")
```

### Available Configs

| Config | Description | Steps |
|--------|-------------|-------|
| A | Traditional sequential chain | 5 |
| B | Budget alternative | 4 |
| C | Multi-synthesis with auditor | 6 |
| D | Extended hybrid | 6 |
| E | Optimized (recommended starting point) | 5 |

Modify the configs in `parallax_compare.py` to create your own.

## Key Features

- **Multi-provider support** - OpenAI, Anthropic, Google, xAI
- **Customizable roles** - define what each model does
- **Customizable order** - chain models in any sequence
- **Cost tracking** - per-step and total cost estimation
- **Latency tracking** - timing for each API call
- **Jury vote** - optional consensus system for resolution

## Customization

Edit the `CONFIGS` dictionary and `run_config_*` methods in `parallax_compare.py` to:
- Change model order
- Modify role prompts
- Add/remove pipeline steps
- Create entirely new configurations

## License

MIT
