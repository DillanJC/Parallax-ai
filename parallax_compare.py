"""
Parallax Multi-Config Comparison Pipeline
Compares three different pipeline configurations:
  A: High Cost (Frontier models)
  B: Cheaper Alternative
  C: User's workflow (multi-synthesis with auditor)
"""

import os
import sys
import json
import time
import argparse
import requests
from dataclasses import dataclass, field
from typing import Optional, Callable
from dotenv import load_dotenv

load_dotenv()


@dataclass
class StepResult:
    """Result from a single API call."""
    model: str
    role: str  # e.g., "wild_explorer", "synthesizer", "auditor"
    response: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class JuryVote:
    """A single jury member's vote on whether the question is resolved."""
    model: str
    vote: str  # "YES" or "NO"
    reasoning: str
    dissent: str = ""  # If NO, what's still missing?
    latency_ms: float = 0
    cost_usd: float = 0


@dataclass
class JuryVerdict:
    """Complete jury verdict from all models."""
    votes: list[JuryVote] = field(default_factory=list)
    unanimous: bool = False
    verdict: str = ""  # "RESOLVED" or "CONTINUE"
    dissenting_opinions: list[str] = field(default_factory=list)

    @property
    def total_cost(self) -> float:
        return sum(v.cost_usd for v in self.votes)

    @property
    def total_latency_ms(self) -> float:
        return sum(v.latency_ms for v in self.votes)

    def summary(self) -> str:
        yes_votes = sum(1 for v in self.votes if v.vote == "YES")
        no_votes = len(self.votes) - yes_votes
        return f"{yes_votes}/{len(self.votes)} vote RESOLVED | Verdict: {self.verdict}"


@dataclass
class PipelineRun:
    """Complete result from a pipeline configuration."""
    config_name: str
    query: str
    steps: list[StepResult] = field(default_factory=list)
    final_output: str = ""
    jury_verdict: JuryVerdict = None

    @property
    def total_latency_ms(self) -> float:
        return sum(s.latency_ms for s in self.steps)

    @property
    def total_tokens(self) -> int:
        return sum(s.total_tokens for s in self.steps)

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    def summary(self) -> dict:
        return {
            "config": self.config_name,
            "steps": len(self.steps),
            "total_latency_sec": round(self.total_latency_ms / 1000, 2),
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 4),
            "models_used": [s.model for s in self.steps],
        }


class MultiProviderClient:
    """Unified client for OpenAI, Anthropic, Google, and xAI."""

    # Pricing per 1K tokens (approximate, as of late 2025)
    PRICING = {
        # OpenAI
        "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
        "gpt-4o": {"input": 0.0025, "output": 0.01},
        "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
        "gpt-4.1": {"input": 0.003, "output": 0.012},
        "gpt-4.1-mini": {"input": 0.0004, "output": 0.0016},
        "gpt-4.1-nano": {"input": 0.0001, "output": 0.0004},
        "gpt-5": {"input": 0.005, "output": 0.015},
        "gpt-5-mini": {"input": 0.0006, "output": 0.0024},
        "gpt-5-nano": {"input": 0.00015, "output": 0.0006},
        "gpt-5-pro": {"input": 0.01, "output": 0.03},
        "gpt-5.1": {"input": 0.006, "output": 0.018},
        "gpt-5.2": {"input": 0.007, "output": 0.021},
        "gpt-5.2-pro": {"input": 0.015, "output": 0.045},
        # Anthropic
        "claude-sonnet-4-20250514": {"input": 0.003, "output": 0.015},
        "claude-opus-4-20250514": {"input": 0.015, "output": 0.075},
        "claude-3-5-haiku-20241022": {"input": 0.0008, "output": 0.004},
        # Google
        "gemini-2.0-flash-lite": {"input": 0.0001, "output": 0.0004},
        "gemini-2.0-flash": {"input": 0.0002, "output": 0.0008},
        "gemini-2.5-flash": {"input": 0.0003, "output": 0.0012},
        "gemini-2.5-pro": {"input": 0.00125, "output": 0.005},
        "gemini-3-pro-preview": {"input": 0.002, "output": 0.008},
        # xAI
        "grok-3-mini": {"input": 0.0003, "output": 0.0012},
        "grok-3": {"input": 0.001, "output": 0.004},
        "grok-4-0709": {"input": 0.005, "output": 0.015},
        "grok-4-fast-reasoning": {"input": 0.003, "output": 0.012},
    }

    def __init__(self):
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.google_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        self.xai_key = os.getenv("XAI_API_KEY")

        self._init_clients()

    def _init_clients(self):
        """Initialize API clients."""
        self.clients = {}

        if self.anthropic_key:
            import anthropic
            self.clients["anthropic"] = anthropic.Anthropic(api_key=self.anthropic_key)

        if self.openai_key:
            import openai
            self.clients["openai"] = openai.OpenAI(api_key=self.openai_key)

        if self.google_key:
            import google.generativeai as genai
            genai.configure(api_key=self.google_key)
            self.clients["google"] = genai

        # xAI uses OpenAI-compatible API
        if self.xai_key:
            import openai
            self.clients["xai"] = openai.OpenAI(
                api_key=self.xai_key,
                base_url="https://api.x.ai/v1"
            )

    def _estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Estimate cost for a call."""
        # Find matching pricing (partial match)
        pricing = None
        for model_key, rates in self.PRICING.items():
            if model_key in model or model in model_key:
                pricing = rates
                break

        if not pricing:
            # Default fallback
            pricing = {"input": 0.001, "output": 0.003}

        return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1000

    def call(
        self,
        model: str,
        prompt: str,
        system: str = "",
        role: str = "assistant"
    ) -> StepResult:
        """Universal call method - routes to appropriate provider."""

        start = time.perf_counter()

        if "claude" in model.lower():
            response, in_tok, out_tok = self._call_anthropic(model, prompt, system)
        elif "gemini" in model.lower():
            response, in_tok, out_tok = self._call_google(model, prompt, system)
        elif "grok" in model.lower():
            response, in_tok, out_tok = self._call_xai(model, prompt, system)
        else:
            # Default to OpenAI
            response, in_tok, out_tok = self._call_openai(model, prompt, system)

        latency = (time.perf_counter() - start) * 1000
        cost = self._estimate_cost(model, in_tok, out_tok)

        return StepResult(
            model=model,
            role=role,
            response=response,
            latency_ms=latency,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost
        )

    def _call_anthropic(self, model: str, prompt: str, system: str) -> tuple[str, int, int]:
        """Call Anthropic/Claude API."""
        if "anthropic" not in self.clients:
            raise ValueError("Anthropic API key not configured")

        response = self.clients["anthropic"].messages.create(
            model=model,
            max_tokens=4096,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": prompt}]
        )

        return (
            response.content[0].text,
            response.usage.input_tokens,
            response.usage.output_tokens
        )

    def _call_openai(self, model: str, prompt: str, system: str) -> tuple[str, int, int]:
        """Call OpenAI API."""
        if "openai" not in self.clients:
            raise ValueError("OpenAI API key not configured")

        # Newer models (gpt-5+) use max_completion_tokens, older use max_tokens
        token_param = "max_completion_tokens" if any(x in model for x in ["gpt-5", "gpt-4.1"]) else "max_tokens"

        response = self.clients["openai"].chat.completions.create(
            model=model,
            **{token_param: 4096},
            messages=[
                {"role": "system", "content": system or "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ]
        )

        return (
            response.choices[0].message.content,
            response.usage.prompt_tokens,
            response.usage.completion_tokens
        )

    def _call_google(self, model: str, prompt: str, system: str) -> tuple[str, int, int]:
        """Call Google/Gemini API."""
        if "google" not in self.clients:
            raise ValueError("Google API key not configured")

        genai = self.clients["google"]

        # Gemini handles system prompt differently
        full_prompt = f"{system}\n\n{prompt}" if system else prompt

        gen_model = genai.GenerativeModel(model)
        response = gen_model.generate_content(full_prompt)

        # Token counting
        try:
            in_tokens = gen_model.count_tokens(full_prompt).total_tokens
            out_tokens = gen_model.count_tokens(response.text).total_tokens
        except Exception:
            in_tokens = len(full_prompt) // 4
            out_tokens = len(response.text) // 4

        return response.text, in_tokens, out_tokens

    def _call_xai(self, model: str, prompt: str, system: str) -> tuple[str, int, int]:
        """Call xAI/Grok API (OpenAI-compatible)."""
        if "xai" not in self.clients:
            raise ValueError("xAI API key not configured")

        response = self.clients["xai"].chat.completions.create(
            model=model,
            max_tokens=4096,
            messages=[
                {"role": "system", "content": system or "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ]
        )

        return (
            response.choices[0].message.content,
            response.usage.prompt_tokens,
            response.usage.completion_tokens
        )


class ParallaxCompare:
    """Runs and compares different pipeline configurations."""

    # Model configurations for each pipeline
    CONFIGS = {
        "A": {
            "name": "High Cost (Frontier)",
            "models": {
                "explorer": "gpt-3.5-turbo",
                "grok": "grok-3",
                "gemini": "gemini-2.5-pro",
                "refiner": "gpt-5.2",
                "synthesizer": "claude-sonnet-4-20250514",
            }
        },
        "B": {
            "name": "Cheaper Alternative",
            "models": {
                "explorer": "gemini-2.0-flash-lite",
                "grok": "grok-3-mini",
                "refiner": "gpt-4o",
                "synthesizer": "claude-sonnet-4-20250514",
            }
        },
        "C": {
            "name": "User Workflow (Multi-Synthesis)",
            "models": {
                "wild_explorer": "gemini-2.0-flash-lite",
                "synthesizer": "claude-sonnet-4-20250514",
                "structured": "gpt-4o",
                "auditor": "grok-3-mini",
            }
        },
        "D": {
            "name": "Frontier Hybrid (Best of Both)",
            "models": {
                "wild_explorer": "gemini-2.5-pro",
                "synthesizer": "claude-sonnet-4-20250514",
                "structured": "gpt-5.2",
                "auditor": "grok-3",
            }
        },
        "E": {
            "name": "Optimized Frontier (5-step)",
            "models": {
                "wild_explorer": "gemini-2.5-pro",
                "structured": "gpt-5.2",
                "synthesizer": "claude-sonnet-4-20250514",
                "auditor": "grok-3",
            }
        }
    }

    def __init__(self):
        self.client = MultiProviderClient()

    def run_config_a(self, query: str, verbose: bool = False) -> PipelineRun:
        """
        Config A: High Cost (Frontier)
        gpt-3.5-turbo → grok-3 → gemini-2.5-pro → gpt-5.2 → claude-sonnet-4
        """
        run = PipelineRun(config_name="A: High Cost (Frontier)", query=query)
        models = self.CONFIGS["A"]["models"]
        context = f"Original Query: {query}\n\n"

        # Step 1: GPT-3.5 (weak explorer)
        if verbose:
            print("[A-1/5] GPT-3.5-turbo (initial exploration)...")

        step1 = self.client.call(
            models["explorer"],
            query,
            system="Provide your raw, unfiltered perspective on this question. Don't overthink - give your initial take.",
            role="weak_explorer"
        )
        run.steps.append(step1)
        context += f"--- Initial Take (GPT-3.5) ---\n{step1.response}\n\n"

        if verbose:
            print(f"      {step1.latency_ms:.0f}ms, ${step1.cost_usd:.4f}")

        # Step 2: Grok-3 (unique perspective)
        if verbose:
            print("[A-2/5] Grok-3 (unique perspective)...")

        step2 = self.client.call(
            models["grok"],
            f"{context}---\n\nGiven this initial take, add your unique perspective. What's being missed? What's the real truth here?",
            system="You're Grok. Be direct, cut through assumptions, add perspectives others might avoid.",
            role="grok_perspective"
        )
        run.steps.append(step2)
        context += f"--- Grok's Perspective ---\n{step2.response}\n\n"

        if verbose:
            print(f"      {step2.latency_ms:.0f}ms, ${step2.cost_usd:.4f}")

        # Step 3: Gemini-2.5-Pro (factual/scientific)
        if verbose:
            print("[A-3/5] Gemini-2.5-Pro (factual refinement)...")

        step3 = self.client.call(
            models["gemini"],
            f"{context}---\n\nReview these perspectives. Add factual grounding, scientific context, and identify any claims that need verification.",
            system="You are a rigorous analyst. Ground speculation in facts, cite knowledge where relevant, identify gaps.",
            role="factual_grounding"
        )
        run.steps.append(step3)
        context += f"--- Factual Grounding (Gemini) ---\n{step3.response}\n\n"

        if verbose:
            print(f"      {step3.latency_ms:.0f}ms, ${step3.cost_usd:.4f}")

        # Step 4: GPT-5.2 (reasoning refinement)
        if verbose:
            print("[A-4/5] GPT-5.2 (reasoning refinement)...")

        step4 = self.client.call(
            models["refiner"],
            f"{context}---\n\nSynthesize and refine the reasoning across all perspectives. Identify the strongest arguments and resolve contradictions.",
            system="You are an expert reasoner. Identify logical strengths, weaknesses, and build toward a coherent position.",
            role="reasoning_refiner"
        )
        run.steps.append(step4)
        context += f"--- Refined Reasoning (GPT-5.2) ---\n{step4.response}\n\n"

        if verbose:
            print(f"      {step4.latency_ms:.0f}ms, ${step4.cost_usd:.4f}")

        # Step 5: Claude (final synthesis)
        if verbose:
            print("[A-5/5] Claude Sonnet (final synthesis)...")

        step5 = self.client.call(
            models["synthesizer"],
            f"""{context}---

Create a final synthesis that:
1. Captures the key insights from each perspective
2. Resolves tensions between viewpoints
3. Presents a clear, actionable conclusion
4. Notes remaining uncertainties or areas for further exploration

Format with clear headers.""",
            system="You are an expert synthesizer. Preserve distinct viewpoints while building toward unified understanding.",
            role="final_synthesizer"
        )
        run.steps.append(step5)
        run.final_output = step5.response

        if verbose:
            print(f"      {step5.latency_ms:.0f}ms, ${step5.cost_usd:.4f}")

        return run

    def run_config_b(self, query: str, verbose: bool = False) -> PipelineRun:
        """
        Config B: Cheaper Alternative
        gemini-2.0-flash-lite → grok-3-mini → gpt-4o → claude-sonnet-4
        """
        run = PipelineRun(config_name="B: Cheaper Alternative", query=query)
        models = self.CONFIGS["B"]["models"]
        context = f"Original Query: {query}\n\n"

        # Step 1: Gemini Flash Lite (cheap explorer)
        if verbose:
            print("[B-1/4] Gemini-2.0-flash-lite (initial exploration)...")

        step1 = self.client.call(
            models["explorer"],
            query,
            system="Provide your initial perspective on this question.",
            role="cheap_explorer"
        )
        run.steps.append(step1)
        context += f"--- Initial Take (Gemini Flash Lite) ---\n{step1.response}\n\n"

        if verbose:
            print(f"      {step1.latency_ms:.0f}ms, ${step1.cost_usd:.4f}")

        # Step 2: Grok-3-mini
        if verbose:
            print("[B-2/4] Grok-3-mini (alternative perspective)...")

        step2 = self.client.call(
            models["grok"],
            f"{context}---\n\nAdd your perspective. What's the real story here?",
            system="Be direct and honest. Cut through any fluff.",
            role="grok_mini"
        )
        run.steps.append(step2)
        context += f"--- Grok's Take ---\n{step2.response}\n\n"

        if verbose:
            print(f"      {step2.latency_ms:.0f}ms, ${step2.cost_usd:.4f}")

        # Step 3: GPT-4o (refinement)
        if verbose:
            print("[B-3/4] GPT-4o (structured refinement)...")

        step3 = self.client.call(
            models["refiner"],
            f"{context}---\n\nRefine and structure these perspectives into a coherent analysis.",
            system="Provide structured, balanced analysis.",
            role="refiner"
        )
        run.steps.append(step3)
        context += f"--- Structured Analysis (GPT-4o) ---\n{step3.response}\n\n"

        if verbose:
            print(f"      {step3.latency_ms:.0f}ms, ${step3.cost_usd:.4f}")

        # Step 4: Claude (synthesis)
        if verbose:
            print("[B-4/4] Claude Sonnet (final synthesis)...")

        step4 = self.client.call(
            models["synthesizer"],
            f"""{context}---

Create a final synthesis with clear conclusions and key takeaways.""",
            system="Synthesize these perspectives into a unified, actionable response.",
            role="final_synthesizer"
        )
        run.steps.append(step4)
        run.final_output = step4.response

        if verbose:
            print(f"      {step4.latency_ms:.0f}ms, ${step4.cost_usd:.4f}")

        return run

    def run_config_c(self, query: str, verbose: bool = False) -> PipelineRun:
        """
        Config C: User's Workflow (Multi-Synthesis with Auditor)
        gemini (wild) → claude (synth1) → gpt (structured) → claude (synth2) → grok (audit) → claude (final)
        """
        run = PipelineRun(config_name="C: User Workflow (Multi-Synthesis)", query=query)
        models = self.CONFIGS["C"]["models"]

        # Step 1: Gemini - Wild Extreme Explorer
        if verbose:
            print("[C-1/6] Gemini-flash-lite (WILD EXTREME exploration)...")

        step1 = self.client.call(
            models["wild_explorer"],
            query,
            system="""You are a wild, creative explorer. Your directive is to TAKE THINGS TO THEIR WILDEST EXTREME.
- Push every idea to its logical (or illogical) conclusion
- Explore the most radical possibilities
- Don't self-censor or play it safe
- If there's a crazy angle, explore it
- Think sci-fi, think revolutionary, think "what if we had no constraints?"
Be bold. Be wild. Go to the edges.""",
            role="wild_explorer"
        )
        run.steps.append(step1)
        wild_take = step1.response

        if verbose:
            print(f"      {step1.latency_ms:.0f}ms, ${step1.cost_usd:.4f}")

        # Step 2: Claude - First Synthesis
        if verbose:
            print("[C-2/6] Claude Sonnet (synthesis #1 - processing wild take)...")

        step2 = self.client.call(
            models["synthesizer"],
            f"""Original Query: {query}

--- WILD EXPLORATION (Gemini) ---
{wild_take}

---

Process this wild exploration:
1. Identify the most interesting/viable ideas from the extreme thinking
2. Note which wild ideas have seeds of genuine insight
3. Flag what's purely speculative vs. what could be grounded
4. Prepare a refined version for structured analysis""",
            system="You are processing wild, extreme ideas. Extract the valuable signals from the creative noise.",
            role="synthesizer_1"
        )
        run.steps.append(step2)
        synth1 = step2.response

        if verbose:
            print(f"      {step2.latency_ms:.0f}ms, ${step2.cost_usd:.4f}")

        # Step 3: GPT - Structured/Safe Analysis
        if verbose:
            print("[C-3/6] GPT-4o (structured, play-it-safe analysis)...")

        step3 = self.client.call(
            models["structured"],
            f"""Original Query: {query}

--- PROCESSED WILD IDEAS ---
{synth1}

---

Your role is to be the STRUCTURED, PLAY-IT-SAFE voice:
1. Ground these ideas in practical reality
2. Identify risks, constraints, and limitations
3. Propose structured, actionable approaches
4. Keep things organized and methodical
5. Point out what could actually work vs. what's wishful thinking

Be the responsible adult in the room.""",
            system="You are the structured, careful analyst. Ground speculation in reality. Organize and systematize.",
            role="structured_safe"
        )
        run.steps.append(step3)
        structured = step3.response

        if verbose:
            print(f"      {step3.latency_ms:.0f}ms, ${step3.cost_usd:.4f}")

        # Step 4: Claude - Second Synthesis
        if verbose:
            print("[C-4/6] Claude Sonnet (synthesis #2 - balancing wild + structured)...")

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
1. Find the middle ground between wild innovation and practical constraints
2. Identify which bold ideas survive structured scrutiny
3. Propose a path forward that's ambitious but grounded
4. Note tensions that remain unresolved""",
            system="Balance creativity with practicality. Find the sweet spot between bold and safe.",
            role="synthesizer_2"
        )
        run.steps.append(step4)
        synth2 = step4.response

        if verbose:
            print(f"      {step4.latency_ms:.0f}ms, ${step4.cost_usd:.4f}")

        # Step 5: Grok - Auditor (BS Detector)
        if verbose:
            print("[C-5/6] Grok-3-mini (AUDITOR - cutting through BS)...")

        step5 = self.client.call(
            models["auditor"],
            f"""Original Query: {query}

--- CURRENT SYNTHESIS ---
{synth2}

---

You are the AUDITOR. Your job is to CUT THROUGH THE BULLSHIT and tell the truth:
1. What's actually solid vs. what's hand-wavy?
2. What are they dancing around or avoiding?
3. What's the REAL answer here, stripped of hedging?
4. What would a straight-talking expert actually say?
5. Rate the synthesis: Is it useful or is it fluff?

Be brutally honest. No corporate speak. No hedging. Just truth.""",
            system="You are Grok, the auditor. Cut through BS. Be direct. Tell the truth others won't.",
            role="auditor"
        )
        run.steps.append(step5)
        audit = step5.response

        if verbose:
            print(f"      {step5.latency_ms:.0f}ms, ${step5.cost_usd:.4f}")

        # Step 6: Claude - Final Synthesis
        if verbose:
            print("[C-6/6] Claude Sonnet (FINAL synthesis - incorporating audit)...")

        step6 = self.client.call(
            models["synthesizer"],
            f"""Original Query: {query}

--- JOURNEY SO FAR ---
Wild Exploration → First Synthesis → Structured Analysis → Second Synthesis

--- AUDITOR'S VERDICT ---
{audit}

--- SECOND SYNTHESIS (pre-audit) ---
{synth2}

---

Create the FINAL synthesis:
1. Take the auditor's critique seriously - address the BS that was called out
2. Strengthen the weak points that were identified
3. Keep what survived the audit
4. Deliver a clear, honest, actionable final answer
5. Be direct about what you know vs. don't know

This is the final output the user will see. Make it count.""",
            system="Deliver the final, audit-hardened synthesis. Be clear, honest, and actionable.",
            role="final_synthesizer"
        )
        run.steps.append(step6)
        run.final_output = step6.response

        if verbose:
            print(f"      {step6.latency_ms:.0f}ms, ${step6.cost_usd:.4f}")

        return run

    def run_config_d(self, query: str, verbose: bool = False) -> PipelineRun:
        """
        Config D: Frontier Hybrid (Best of Both)
        Your workflow with frontier models:
        gemini-2.5-pro (wild) → claude (synth1) → gpt-5.2 (structured) → claude (synth2) → grok-3 (audit) → claude (final)
        """
        run = PipelineRun(config_name="D: Frontier Hybrid (Best of Both)", query=query)
        models = self.CONFIGS["D"]["models"]

        # Step 1: Gemini 2.5 Pro - Wild Extreme Explorer (with Google access)
        if verbose:
            print("[D-1/6] Gemini-2.5-Pro (WILD EXTREME exploration + Google knowledge)...")

        step1 = self.client.call(
            models["wild_explorer"],
            query,
            system="""You are a wild, creative explorer with access to vast knowledge. Your directive is to TAKE THINGS TO THEIR WILDEST EXTREME.

- Push every idea to its logical (or illogical) conclusion
- Explore the most radical possibilities and cutting-edge developments
- Draw on your deep knowledge to find unexpected connections
- Don't self-censor or play it safe
- If there's a crazy angle, explore it thoroughly
- Think sci-fi, think revolutionary, think "what if we had no constraints?"
- Bring in real research, emerging tech, and frontier thinking

Be bold. Be wild. Go to the absolute edges of what's possible.""",
            role="wild_explorer_frontier"
        )
        run.steps.append(step1)
        wild_take = step1.response

        if verbose:
            print(f"      {step1.latency_ms:.0f}ms, ${step1.cost_usd:.4f}")

        # Step 2: Claude - First Synthesis
        if verbose:
            print("[D-2/6] Claude Sonnet (synthesis #1 - processing wild frontier take)...")

        step2 = self.client.call(
            models["synthesizer"],
            f"""Original Query: {query}

--- WILD FRONTIER EXPLORATION (Gemini 2.5 Pro) ---
{wild_take}

---

Process this wild frontier exploration:
1. Identify the most interesting and viable ideas from the extreme thinking
2. Note which wild ideas have seeds of genuine breakthrough potential
3. Flag what's speculative vs. what's grounded in real emerging trends
4. Extract the most promising threads for structured analysis
5. Preserve the ambitious energy while noting reality constraints""",
            system="You are processing wild, frontier ideas from a powerful AI. Extract the valuable signals and breakthrough potential from the creative exploration.",
            role="synthesizer_1"
        )
        run.steps.append(step2)
        synth1 = step2.response

        if verbose:
            print(f"      {step2.latency_ms:.0f}ms, ${step2.cost_usd:.4f}")

        # Step 3: GPT-5.2 - Structured/Safe Analysis (Frontier reasoning)
        if verbose:
            print("[D-3/6] GPT-5.2 (structured, rigorous analysis)...")

        step3 = self.client.call(
            models["structured"],
            f"""Original Query: {query}

--- PROCESSED WILD IDEAS ---
{synth1}

---

Your role is to apply RIGOROUS STRUCTURED ANALYSIS:
1. Ground these ideas in practical reality and current constraints
2. Identify risks, limitations, and implementation challenges
3. Propose structured, actionable approaches with clear steps
4. Apply logical reasoning to separate viable from wishful
5. Organize into a coherent framework
6. Be thorough but honest about what actually works

Bring your full reasoning capability to bear. Be the rigorous analyst.""",
            system="You are a world-class analyst. Apply rigorous reasoning, structure complex ideas, and ground speculation in reality while preserving genuine innovation.",
            role="structured_frontier"
        )
        run.steps.append(step3)
        structured = step3.response

        if verbose:
            print(f"      {step3.latency_ms:.0f}ms, ${step3.cost_usd:.4f}")

        # Step 4: Claude - Second Synthesis
        if verbose:
            print("[D-4/6] Claude Sonnet (synthesis #2 - balancing wild + structured)...")

        step4 = self.client.call(
            models["synthesizer"],
            f"""Original Query: {query}

--- WILD FRONTIER EXPLORATION ---
{wild_take}

--- FIRST SYNTHESIS ---
{synth1}

--- RIGOROUS STRUCTURED ANALYSIS ---
{structured}

---

Create a balanced synthesis that:
1. Finds the sweet spot between frontier innovation and practical constraints
2. Identifies which bold ideas survive rigorous scrutiny
3. Proposes a path forward that's ambitious AND grounded
4. Preserves breakthrough potential while acknowledging real limitations
5. Notes tensions that remain unresolved and why they matter""",
            system="Balance frontier creativity with rigorous analysis. Find the path that's both ambitious and achievable.",
            role="synthesizer_2"
        )
        run.steps.append(step4)
        synth2 = step4.response

        if verbose:
            print(f"      {step4.latency_ms:.0f}ms, ${step4.cost_usd:.4f}")

        # Step 5: Grok-3 - Auditor (Full power BS Detector)
        if verbose:
            print("[D-5/6] Grok-3 (AUDITOR - cutting through ALL the BS)...")

        step5 = self.client.call(
            models["auditor"],
            f"""Original Query: {query}

--- CURRENT SYNTHESIS ---
{synth2}

---

You are the AUDITOR. Your job is to CUT THROUGH ALL THE BULLSHIT and deliver truth:

1. What here is actually solid vs. what's hand-wavy nonsense?
2. What are they dancing around or being diplomatic about?
3. What's the REAL answer here, stripped of all hedging and corporate speak?
4. What would a straight-talking expert with nothing to lose actually say?
5. What's being oversold? What's being undersold?
6. Rate the synthesis: Is it genuinely useful or sophisticated-sounding fluff?
7. What's the one thing they should actually DO based on all this?

Be brutally honest. No diplomatic language. No hedging. No "it depends."
Channel your inner truth-teller. The user needs to know what's ACTUALLY true.""",
            system="You are Grok, the ultimate auditor. Cut through all BS with surgical precision. Be direct, be honest, be useful. Tell them what they actually need to hear.",
            role="auditor_frontier"
        )
        run.steps.append(step5)
        audit = step5.response

        if verbose:
            print(f"      {step5.latency_ms:.0f}ms, ${step5.cost_usd:.4f}")

        # Step 6: Claude - Final Synthesis
        if verbose:
            print("[D-6/6] Claude Sonnet (FINAL synthesis - audit-hardened)...")

        step6 = self.client.call(
            models["synthesizer"],
            f"""Original Query: {query}

--- THE JOURNEY ---
1. Wild Frontier Exploration (Gemini 2.5 Pro): Pushed to the edges
2. First Synthesis: Extracted breakthrough potential
3. Rigorous Analysis (GPT-5.2): Applied structured reasoning
4. Second Synthesis: Balanced innovation with reality
5. Audit (Grok-3): Cut through the BS

--- AUDITOR'S VERDICT ---
{audit}

--- PRE-AUDIT SYNTHESIS ---
{synth2}

---

Create the FINAL synthesis:
1. Take the auditor's critique seriously - address every point of BS that was called out
2. Strengthen the weak points that were identified
3. Keep what survived the audit intact
4. Deliver a clear, honest, actionable final answer
5. Be direct about what you know, what you don't, and what actually matters
6. If the auditor was right about something uncomfortable, say it plainly

This is the definitive output. Combine frontier ambition with brutal honesty.
Make it genuinely useful, not just impressive-sounding.""",
            system="Deliver the final, audit-hardened synthesis. Combine the best of frontier thinking with brutal honesty. Be clear, be direct, be genuinely useful.",
            role="final_synthesizer"
        )
        run.steps.append(step6)
        run.final_output = step6.response

        if verbose:
            print(f"      {step6.latency_ms:.0f}ms, ${step6.cost_usd:.4f}")

        return run

    def run_config_e(self, query: str, verbose: bool = False) -> PipelineRun:
        """
        Config E: Optimized Frontier (5-step)
        Tweaks applied:
        - Tighter Gemini prompt (grounded wild exploration)
        - Model-specific prompts leveraging each model's strengths
        - Reduced to 2 Claude calls (was 3)
        - Sharper Grok audit prompt

        Flow: Gemini (wild) → GPT-5.2 (structured) → Claude (synthesis) → Grok (audit) → Claude (final)
        """
        run = PipelineRun(config_name="E: Optimized Frontier (5-step)", query=query)
        models = self.CONFIGS["E"]["models"]

        # Step 1: Gemini 2.5 Pro - Wild Explorer (TIGHTENED PROMPT)
        if verbose:
            print("[E-1/5] Gemini-2.5-Pro (grounded wild exploration)...")

        step1 = self.client.call(
            models["wild_explorer"],
            query,
            system="""You are a creative explorer with deep knowledge access. Your directive: PUSH TO THE EDGES, BUT KEEP ONE FOOT IN REALITY.

YOUR STRENGTHS: Vast knowledge base, research synthesis, connecting disparate fields, identifying emerging trends.

EXPLORATION RULES:
- Push every idea to its most ambitious conclusion
- Draw on cutting-edge research and emerging technologies that EXIST TODAY
- Find unexpected connections across fields
- Explore radical possibilities grounded in real trends
- NO pure sci-fi fantasy - every wild idea must connect to something real
- If you reference future tech, it must be in active development NOW

Be bold and creative, but traceable to reality. Wild ≠ fictional.""",
            role="grounded_wild_explorer"
        )
        run.steps.append(step1)
        wild_take = step1.response
        if verbose:
            print(f"      {step1.latency_ms:.0f}ms, ${step1.cost_usd:.4f}")

        # Step 2: GPT-5.2 - Structured Analysis (MODEL-SPECIFIC PROMPT)
        if verbose:
            print("[E-2/5] GPT-5.2 (rigorous logical analysis)...")

        step2 = self.client.call(
            models["structured"],
            f"""Original Query: {query}

--- WILD EXPLORATION (Gemini) ---
{wild_take}

---

YOUR STRENGTHS: Rigorous logical reasoning, mathematical precision, structured analysis, identifying flaws in arguments.

YOUR TASK:
1. Apply rigorous logical analysis to each idea presented
2. Identify which claims are well-supported vs. speculative
3. Find logical gaps, unstated assumptions, and potential failure modes
4. Organize into a clear analytical framework
5. Propose structured, actionable approaches with explicit trade-offs
6. Rate the strength of evidence for each major claim

Be the rigorous analyst. If reasoning is weak, say so directly.""",
            system="You are a world-class logical analyst. Apply mathematical rigor to ideas. Identify weak reasoning. Structure complex problems clearly.",
            role="rigorous_analyst"
        )
        run.steps.append(step2)
        structured = step2.response
        if verbose:
            print(f"      {step2.latency_ms:.0f}ms, ${step2.cost_usd:.4f}")

        # Step 3: Claude - Synthesis (MODEL-SPECIFIC PROMPT)
        if verbose:
            print("[E-3/5] Claude Sonnet (nuanced synthesis)...")

        step3 = self.client.call(
            models["synthesizer"],
            f"""Original Query: {query}

--- WILD EXPLORATION (Gemini) ---
{wild_take}

--- RIGOROUS ANALYSIS (GPT-5.2) ---
{structured}

---

YOUR STRENGTHS: Nuanced thinking, balancing competing perspectives, finding synthesis between extremes, ethical consideration, clear communication.

YOUR TASK:
1. Find the valuable signal in the wild exploration that survived rigorous analysis
2. Identify genuine tensions that can't be easily resolved
3. Synthesize a position that's ambitious but intellectually honest
4. Note what you're uncertain about and why
5. Preserve creative breakthroughs while acknowledging real constraints
6. Be direct about trade-offs rather than papering over them

Create a synthesis that a thoughtful person could actually use.""",
            system="Balance creativity with rigor. Find nuance without losing clarity. Be honest about uncertainty.",
            role="nuanced_synthesizer"
        )
        run.steps.append(step3)
        synthesis = step3.response
        if verbose:
            print(f"      {step3.latency_ms:.0f}ms, ${step3.cost_usd:.4f}")

        # Step 4: Grok-3 - Auditor (SHARPENED PROMPT)
        if verbose:
            print("[E-4/5] Grok-3 (BS detector + truth extraction)...")

        step4 = self.client.call(
            models["auditor"],
            f"""Original Query: {query}

--- CURRENT SYNTHESIS ---
{synthesis}

---

YOUR STRENGTHS: Cutting through BS, detecting evasion, saying what others won't, finding hidden truths.

YOUR TASK - BE BRUTALLY HONEST:
1. What's actually solid vs. hand-wavy nonsense?
2. What are they dancing around or being diplomatic about?
3. What's the REAL answer, stripped of all hedging?
4. What would a straight-talking expert with nothing to lose say?
5. What's being oversold? What's being undersold?
6. **CRITICAL: What's the ONE uncomfortable truth they're avoiding because it's hard to say?**
7. Rate the synthesis: genuinely useful (8-10), mixed (5-7), or sophisticated fluff (1-4)?
8. What's the ONE thing they should actually DO?

No diplomatic language. No "on the other hand." Just truth.""",
            system="You are the ultimate BS detector. Find what's being hidden. Say what others won't. Be useful, not just critical.",
            role="truth_detector"
        )
        run.steps.append(step4)
        audit = step4.response
        if verbose:
            print(f"      {step4.latency_ms:.0f}ms, ${step4.cost_usd:.4f}")

        # Step 5: Claude - Final Synthesis (AUDIT-HARDENED)
        if verbose:
            print("[E-5/5] Claude Sonnet (audit-hardened final)...")

        step5 = self.client.call(
            models["synthesizer"],
            f"""Original Query: {query}

--- THE JOURNEY ---
1. Grounded Wild Exploration (Gemini): Pushed boundaries with real foundations
2. Rigorous Analysis (GPT-5.2): Applied logical scrutiny
3. Nuanced Synthesis (Claude): Balanced perspectives
4. Truth Audit (Grok): Cut through the BS

--- GROK'S AUDIT ---
{audit}

--- PRE-AUDIT SYNTHESIS ---
{synthesis}

---

CREATE THE FINAL OUTPUT:
1. Take every critique from Grok seriously - address each point
2. Say the uncomfortable truth that was identified - don't dodge it
3. Keep what survived the audit, strengthen what was weak
4. Be direct about what you know, don't know, and can't know
5. If Grok was right about something hard, say it plainly
6. End with the clearest possible actionable guidance

This is the definitive answer. Combine ambition with honesty. Make it genuinely useful.""",
            system="Deliver the final, audit-hardened synthesis. Address every critique. Be honest about hard truths. Make it actionable.",
            role="final_synthesizer"
        )
        run.steps.append(step5)
        run.final_output = step5.response
        if verbose:
            print(f"      {step5.latency_ms:.0f}ms, ${step5.cost_usd:.4f}")

        return run

    def jury_vote(
        self,
        query: str,
        final_output: str,
        verbose: bool = False
    ) -> JuryVerdict:
        """
        Jury Vote System - All models vote on whether the question is resolved.
        Like a jury reaching a verdict - only unanimous YES concludes the discussion.

        Returns JuryVerdict with votes from all 4 models.
        """
        verdict = JuryVerdict()

        jury_prompt = f"""ORIGINAL QUESTION:
{query}

FINAL ANSWER PROVIDED:
{final_output}

---

You are a JURY MEMBER deciding if this question has been adequately answered.

VOTE either YES or NO:
- YES = The question has been sufficiently answered. The user can act on this.
- NO = Something important is still missing, unclear, or wrong.

RESPOND IN THIS EXACT FORMAT:
VOTE: [YES or NO]
REASONING: [1-2 sentences on why]
DISSENT: [If NO, what specific thing is missing or needs more work? If YES, leave blank]

Be honest. Don't vote YES just to be agreeable. If something is genuinely missing, say NO."""

        jury_models = [
            ("gemini-2.5-pro", "Gemini"),
            ("gpt-5.2", "GPT-5.2"),
            ("grok-3", "Grok-3"),
            ("claude-sonnet-4-20250514", "Claude"),
        ]

        if verbose:
            print("\n" + "=" * 50)
            print("JURY DELIBERATION")
            print("=" * 50)

        for model_id, model_name in jury_models:
            if verbose:
                print(f"[JURY] {model_name} voting...")

            start = time.perf_counter()
            result = self.client.call(
                model_id,
                jury_prompt,
                system="You are a jury member. Vote honestly on whether the question is resolved. Format your response exactly as requested.",
                role="jury_member"
            )
            latency = (time.perf_counter() - start) * 1000

            # Parse the vote
            response = result.response.upper()
            vote = "YES" if "VOTE: YES" in response or "VOTE:YES" in response else "NO"

            # Extract reasoning and dissent
            reasoning = ""
            dissent = ""

            lines = result.response.split("\n")
            for i, line in enumerate(lines):
                if line.strip().upper().startswith("REASONING:"):
                    reasoning = line.split(":", 1)[1].strip() if ":" in line else ""
                    # Check if reasoning continues on next lines
                    for j in range(i+1, len(lines)):
                        if lines[j].strip().upper().startswith("DISSENT:"):
                            break
                        if lines[j].strip():
                            reasoning += " " + lines[j].strip()
                elif line.strip().upper().startswith("DISSENT:"):
                    dissent = line.split(":", 1)[1].strip() if ":" in line else ""
                    # Check if dissent continues on next lines
                    for j in range(i+1, len(lines)):
                        if lines[j].strip():
                            dissent += " " + lines[j].strip()

            jury_vote = JuryVote(
                model=model_name,
                vote=vote,
                reasoning=reasoning[:500],  # Truncate if too long
                dissent=dissent[:500] if vote == "NO" else "",
                latency_ms=latency,
                cost_usd=result.cost_usd
            )
            verdict.votes.append(jury_vote)

            if verbose:
                print(f"      {model_name}: {vote} ({latency:.0f}ms, ${result.cost_usd:.4f})")
                if vote == "NO" and dissent:
                    print(f"         Dissent: {dissent[:100]}...")

        # Determine final verdict
        yes_count = sum(1 for v in verdict.votes if v.vote == "YES")
        verdict.unanimous = yes_count == len(verdict.votes)
        verdict.verdict = "RESOLVED" if verdict.unanimous else "CONTINUE"
        verdict.dissenting_opinions = [
            f"{v.model}: {v.dissent}" for v in verdict.votes if v.vote == "NO" and v.dissent
        ]

        if verbose:
            print("\n" + "-" * 50)
            print(f"VERDICT: {verdict.verdict} ({yes_count}/{len(verdict.votes)} voted YES)")
            if verdict.dissenting_opinions:
                print("DISSENTING OPINIONS:")
                for opinion in verdict.dissenting_opinions:
                    print(f"  - {opinion[:150]}...")
            print("-" * 50)

        return verdict

    def run_config_e_with_jury(
        self,
        query: str,
        verbose: bool = False,
        max_rounds: int = 3
    ) -> PipelineRun:
        """
        Run Config E with jury vote system.
        Continues until unanimous verdict or max_rounds reached.
        """
        round_num = 1
        accumulated_context = ""

        while round_num <= max_rounds:
            if verbose:
                print(f"\n{'='*70}")
                print(f"ROUND {round_num}/{max_rounds}")
                print('='*70)

            # Run the pipeline
            if round_num == 1:
                run = self.run_config_e(query, verbose=verbose)
            else:
                # Subsequent rounds include previous context and dissent
                enhanced_query = f"""{query}

PREVIOUS ROUND OUTPUT:
{run.final_output}

JURY DISSENT TO ADDRESS:
{chr(10).join(run.jury_verdict.dissenting_opinions)}

Please address the specific concerns raised by the jury."""
                run = self.run_config_e(enhanced_query, verbose=verbose)

            # Conduct jury vote
            verdict = self.jury_vote(query, run.final_output, verbose=verbose)
            run.jury_verdict = verdict

            if verdict.unanimous:
                if verbose:
                    print(f"\n*** UNANIMOUS VERDICT REACHED IN ROUND {round_num} ***")
                break

            round_num += 1

            if round_num > max_rounds and verbose:
                print(f"\n*** MAX ROUNDS ({max_rounds}) REACHED - CONCLUDING WITH DISSENT ***")

        return run

    def compare_all(self, query: str, verbose: bool = True) -> dict:
        """Run all configurations and compare results."""
        results = {}

        print("=" * 70)
        print("PARALLAX MULTI-CONFIG COMPARISON")
        print("=" * 70)
        print(f"\nQuery: {query}\n")

        # Run Config A
        print("\n" + "=" * 70)
        print("CONFIG A: High Cost (Frontier)")
        print("=" * 70)
        try:
            results["A"] = self.run_config_a(query, verbose=verbose)
            print(f"\nConfig A Complete: {results['A'].total_latency_ms/1000:.1f}s, ${results['A'].total_cost_usd:.4f}")
        except Exception as e:
            print(f"Config A Failed: {e}")
            results["A"] = None

        # Run Config B
        print("\n" + "=" * 70)
        print("CONFIG B: Cheaper Alternative")
        print("=" * 70)
        try:
            results["B"] = self.run_config_b(query, verbose=verbose)
            print(f"\nConfig B Complete: {results['B'].total_latency_ms/1000:.1f}s, ${results['B'].total_cost_usd:.4f}")
        except Exception as e:
            print(f"Config B Failed: {e}")
            results["B"] = None

        # Run Config C
        print("\n" + "=" * 70)
        print("CONFIG C: User Workflow (Multi-Synthesis)")
        print("=" * 70)
        try:
            results["C"] = self.run_config_c(query, verbose=verbose)
            print(f"\nConfig C Complete: {results['C'].total_latency_ms/1000:.1f}s, ${results['C'].total_cost_usd:.4f}")
        except Exception as e:
            print(f"Config C Failed: {e}")
            results["C"] = None

        # Comparison Summary
        print("\n" + "=" * 70)
        print("COMPARISON SUMMARY")
        print("=" * 70)

        comparison = {"query": query, "configs": {}}

        for key, run in results.items():
            if run:
                comparison["configs"][key] = run.summary()
                print(f"\n{run.config_name}:")
                print(f"  Steps: {len(run.steps)}")
                print(f"  Time: {run.total_latency_ms/1000:.1f}s")
                print(f"  Tokens: {run.total_tokens:,}")
                print(f"  Cost: ${run.total_cost_usd:.4f}")
                print(f"  Output length: {len(run.final_output)} chars")

        # Cost comparison
        if all(results.values()):
            print("\n" + "-" * 40)
            print("COST ANALYSIS:")
            costs = {k: v.total_cost_usd for k, v in results.items()}
            cheapest = min(costs, key=costs.get)
            most_expensive = max(costs, key=costs.get)
            print(f"  Cheapest: Config {cheapest} (${costs[cheapest]:.4f})")
            print(f"  Most Expensive: Config {most_expensive} (${costs[most_expensive]:.4f})")
            print(f"  Ratio: {costs[most_expensive]/costs[cheapest]:.1f}x difference")

        return {"comparison": comparison, "results": results}


def print_outputs(results: dict):
    """Print the final outputs from each config."""
    print("\n" + "=" * 70)
    print("FINAL OUTPUTS")
    print("=" * 70)

    for key in ["A", "B", "C"]:
        run = results.get(key)
        if run:
            print(f"\n{'='*70}")
            print(f"CONFIG {key}: {run.config_name}")
            print("=" * 70)
            print(run.final_output)
            print()


def main():
    parser = argparse.ArgumentParser(
        description="Compare Parallax Pipeline Configurations"
    )
    parser.add_argument("query", nargs="?", help="The query to process")
    parser.add_argument("-c", "--config", choices=["A", "B", "C", "D", "E", "all"], default="all",
                       help="Which config to run (default: all)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    parser.add_argument("-o", "--output", help="Output JSON file")
    parser.add_argument("--show-outputs", action="store_true", help="Show full outputs")
    parser.add_argument("--test", action="store_true", help="Run test query")

    args = parser.parse_args()

    if args.test:
        args.query = "What are the most promising approaches to achieving sustainable nuclear fusion for commercial energy production?"
        args.verbose = True
        args.show_outputs = True

    if not args.query:
        parser.print_help()
        sys.exit(1)

    pipeline = ParallaxCompare()

    if args.config == "all":
        result = pipeline.compare_all(args.query, verbose=args.verbose)
        if args.show_outputs:
            print_outputs(result["results"])
    else:
        if args.config == "A":
            run = pipeline.run_config_a(args.query, verbose=args.verbose)
        elif args.config == "B":
            run = pipeline.run_config_b(args.query, verbose=args.verbose)
        elif args.config == "C":
            run = pipeline.run_config_c(args.query, verbose=args.verbose)
        elif args.config == "D":
            run = pipeline.run_config_d(args.query, verbose=args.verbose)
        else:  # E
            run = pipeline.run_config_e(args.query, verbose=args.verbose)

        print(f"\nComplete: {run.total_latency_ms/1000:.1f}s, ${run.total_cost_usd:.4f}")

        if args.show_outputs:
            print("\n" + "=" * 70)
            print("FINAL OUTPUT")
            print("=" * 70)
            print(run.final_output)

        result = {"config": args.config, "run": run.summary(), "output": run.final_output}

    if args.output:
        # Serialize for JSON
        output_data = {
            "query": args.query,
            "comparison": result.get("comparison", {}),
        }
        if "results" in result:
            output_data["outputs"] = {
                k: v.final_output if v else None
                for k, v in result["results"].items()
            }

        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
