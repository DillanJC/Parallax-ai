# Parallax AI

A multi-model AI orchestration pipeline that chains different LLM providers together for collaborative analysis.

## Philosophy

**Worst-to-best model ordering** prevents anchoring bias - weaker models contribute first without being influenced by stronger ones.

**Grok as auditor** - after synthesis, Grok cuts through the BS and identifies uncomfortable truths the other models are avoiding.

**Jury vote system** - all 4 models vote on whether the question is resolved. Only unanimous agreement concludes the discussion.

## Pipeline Flow (Config E - Optimized)

```
Gemini 2.5 Pro (grounded wild exploration)
    ↓
GPT-5.2 (rigorous logical analysis)
    ↓
Claude Sonnet (nuanced synthesis)
    ↓
Grok-3 (BS detector + truth extraction)
    ↓
Claude Sonnet (audit-hardened final)
    ↓
[Optional] Jury Vote (all 4 models)
```

## Setup

1. Clone the repo
2. Copy `.env.example` to `.env` and add your API keys:
   ```
   ANTHROPIC_API_KEY=sk-ant-...
   OPENAI_API_KEY=sk-proj-...
   GOOGLE_API_KEY=AIza...
   XAI_API_KEY=xai-...
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Run a single query with Config E (optimized 5-step):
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

| Config | Description | Steps | Cost |
|--------|-------------|-------|------|
| A | Frontier models, traditional chain | 5 | ~$0.08 |
| B | Budget alternative | 4 | ~$0.03 |
| C | Multi-synthesis with auditor | 6 | ~$0.07 |
| D | Frontier hybrid (original) | 6 | ~$0.13 |
| E | Optimized frontier (recommended) | 5 | ~$0.10 |

## Key Features

- **Model-specific prompts** - each model is prompted for its unique strengths
- **Cost tracking** - per-step and total cost estimation
- **Latency tracking** - timing for each API call
- **Grok audit** - forces identification of uncomfortable truths
- **Jury vote** - unanimous consensus system for resolution

## Example Output

Grok's audit typically includes:
- What's solid vs. hand-wavy nonsense
- What they're dancing around
- The REAL answer stripped of hedging
- The ONE uncomfortable truth being avoided
- Rating (1-10) of the synthesis quality
- The ONE thing to actually do

## License

MIT
