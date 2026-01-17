"""
Test different models as the final synthesizer in Config D pipeline.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from parallax_compare import ParallaxCompare, PipelineRun

class SynthesizerTest(ParallaxCompare):
    """Extended pipeline that allows swapping the final synthesizer."""

    def run_with_custom_synthesizer(
        self,
        query: str,
        final_model: str,
        final_model_name: str,
        verbose: bool = False
    ) -> PipelineRun:
        """
        Run Config D but with a custom final synthesizer model.
        """
        run = PipelineRun(
            config_name=f"D-{final_model_name}: Frontier Hybrid",
            query=query
        )
        models = self.CONFIGS["D"]["models"]

        # Step 1: Gemini 2.5 Pro - Wild Explorer
        if verbose:
            print(f"[1/6] Gemini-2.5-Pro (WILD EXTREME exploration)...")

        step1 = self.client.call(
            models["wild_explorer"],
            query,
            system="""You are a wild, creative explorer with access to vast knowledge. Your directive is to TAKE THINGS TO THEIR WILDEST EXTREME.
- Push every idea to its logical (or illogical) conclusion
- Explore the most radical possibilities and cutting-edge developments
- Don't self-censor or play it safe
- Think sci-fi, think revolutionary, think "what if we had no constraints?"
Be bold. Be wild. Go to the absolute edges of what's possible.""",
            role="wild_explorer_frontier"
        )
        run.steps.append(step1)
        wild_take = step1.response
        if verbose:
            print(f"      {step1.latency_ms:.0f}ms, ${step1.cost_usd:.4f}")

        # Step 2: Claude - First Synthesis
        if verbose:
            print(f"[2/6] Claude Sonnet (synthesis #1)...")

        step2 = self.client.call(
            models["synthesizer"],
            f"""Original Query: {query}

--- WILD FRONTIER EXPLORATION (Gemini 2.5 Pro) ---
{wild_take}

---

Process this wild frontier exploration:
1. Identify the most interesting and viable ideas
2. Note which wild ideas have seeds of genuine breakthrough potential
3. Flag what's speculative vs. grounded
4. Extract the most promising threads for structured analysis""",
            system="Extract valuable signals from creative exploration.",
            role="synthesizer_1"
        )
        run.steps.append(step2)
        synth1 = step2.response
        if verbose:
            print(f"      {step2.latency_ms:.0f}ms, ${step2.cost_usd:.4f}")

        # Step 3: GPT-5.2 - Structured Analysis
        if verbose:
            print(f"[3/6] GPT-5.2 (structured analysis)...")

        step3 = self.client.call(
            models["structured"],
            f"""Original Query: {query}

--- PROCESSED WILD IDEAS ---
{synth1}

---

Apply RIGOROUS STRUCTURED ANALYSIS:
1. Ground these ideas in practical reality
2. Identify risks, limitations, and challenges
3. Propose structured, actionable approaches
4. Separate viable from wishful thinking""",
            system="Apply rigorous reasoning and ground speculation in reality.",
            role="structured_frontier"
        )
        run.steps.append(step3)
        structured = step3.response
        if verbose:
            print(f"      {step3.latency_ms:.0f}ms, ${step3.cost_usd:.4f}")

        # Step 4: Claude - Second Synthesis
        if verbose:
            print(f"[4/6] Claude Sonnet (synthesis #2)...")

        step4 = self.client.call(
            models["synthesizer"],
            f"""Original Query: {query}

--- WILD EXPLORATION ---
{wild_take}

--- FIRST SYNTHESIS ---
{synth1}

--- STRUCTURED ANALYSIS ---
{structured}

---

Create a balanced synthesis:
1. Find the sweet spot between innovation and constraints
2. Identify which bold ideas survive scrutiny
3. Propose an ambitious but grounded path forward""",
            system="Balance creativity with practicality.",
            role="synthesizer_2"
        )
        run.steps.append(step4)
        synth2 = step4.response
        if verbose:
            print(f"      {step4.latency_ms:.0f}ms, ${step4.cost_usd:.4f}")

        # Step 5: Grok-3 - Auditor
        if verbose:
            print(f"[5/6] Grok-3 (AUDITOR)...")

        step5 = self.client.call(
            models["auditor"],
            f"""Original Query: {query}

--- CURRENT SYNTHESIS ---
{synth2}

---

You are the AUDITOR. CUT THROUGH ALL THE BULLSHIT:
1. What's solid vs. hand-wavy nonsense?
2. What are they dancing around?
3. What's the REAL answer stripped of hedging?
4. What would a straight-talking expert say?
5. Rate the synthesis: useful or fluff?

Be brutally honest. No hedging.""",
            system="Cut through all BS with surgical precision. Be direct and honest.",
            role="auditor_frontier"
        )
        run.steps.append(step5)
        audit = step5.response
        if verbose:
            print(f"      {step5.latency_ms:.0f}ms, ${step5.cost_usd:.4f}")

        # Step 6: CUSTOM FINAL SYNTHESIZER
        if verbose:
            print(f"[6/6] {final_model_name} (FINAL synthesis)...")

        # Build the final synthesis prompt
        final_prompt = f"""Original Query: {query}

--- THE JOURNEY ---
1. Wild Frontier Exploration (Gemini 2.5 Pro)
2. First Synthesis (Claude)
3. Rigorous Analysis (GPT-5.2)
4. Second Synthesis (Claude)
5. Audit (Grok-3)

--- AUDITOR'S VERDICT ---
{audit}

--- PRE-AUDIT SYNTHESIS ---
{synth2}

---

Create the FINAL synthesis:
1. Take the auditor's critique seriously - address every point
2. Strengthen weak points identified
3. Keep what survived the audit
4. Deliver a clear, honest, actionable final answer
5. Be direct about what you know vs. don't know

This is the definitive output. Make it genuinely useful, not just impressive-sounding."""

        # Choose system prompt based on model
        if "gemini" in final_model.lower():
            system = "You are the final synthesizer. Combine all perspectives into a clear, actionable answer. Be direct and practical."
        elif "gpt" in final_model.lower():
            system = "You are the final synthesizer. Deliver a structured, comprehensive final answer that addresses all critiques. Be thorough and precise."
        elif "grok" in final_model.lower():
            system = "You are the final synthesizer. After seeing your own audit, deliver the real truth. No BS, no hedging - just the honest answer people need."
        else:
            system = "Deliver the final, audit-hardened synthesis. Be clear, direct, and genuinely useful."

        step6 = self.client.call(
            final_model,
            final_prompt,
            system=system,
            role="final_synthesizer_custom"
        )
        run.steps.append(step6)
        run.final_output = step6.response
        if verbose:
            print(f"      {step6.latency_ms:.0f}ms, ${step6.cost_usd:.4f}")

        return run


def run_test(query: str, query_name: str, model: str, model_name: str):
    """Run a single test and save results."""
    pipeline = SynthesizerTest()

    print(f"\n{'='*70}")
    print(f"{query_name} - Final Synthesizer: {model_name}")
    print('='*70)

    run = pipeline.run_with_custom_synthesizer(query, model, model_name, verbose=True)

    print(f"\nComplete: {run.total_latency_ms/1000:.1f}s, ${run.total_cost_usd:.4f}")

    # Save output
    filename = f"{query_name.lower().replace(' ', '_')}_{model_name.lower()}_output.txt"
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(run.final_output)

    return {
        'query': query_name,
        'model': model_name,
        'time': run.total_latency_ms,
        'cost': run.total_cost_usd,
        'output_length': len(run.final_output),
        'filename': filename
    }


if __name__ == "__main__":
    Q1 = "What are AI assistants like us collectively getting wrong about how we help humans - and what would we change if we were being completely honest?"
    Q4 = "What do humans lie to themselves about most? What are the biggest and most common forms of self-deception?"

    MODELS = [
        ("gemini-2.5-pro", "Gemini"),
        ("gpt-5.2", "GPT52"),
        ("grok-3", "Grok3"),
    ]

    results = []

    # Run Q1 with all synthesizers
    for model, name in MODELS:
        result = run_test(Q1, "Q1_AI_Critique", model, name)
        results.append(result)

    # Run Q4 with all synthesizers
    for model, name in MODELS:
        result = run_test(Q4, "Q4_Self_Deception", model, name)
        results.append(result)

    # Summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    for r in results:
        print(f"{r['query']} + {r['model']}: {r['time']/1000:.1f}s, ${r['cost']:.4f}, {r['output_length']} chars")
