"""
LLM Agent: OR/MS Paper Writer + Iterative Self-Critique (OpenAI Responses API)

Purpose
-------
Given a user-selected research topic (string), this agent:
1) Frames the problem in a real AI/LLM operational setting
2) Drafts an OR-style paper (Intro, Literature, Model, Analysis/Results, Numerical, Managerial)
3) Critiques the model rigorously (OR standards), revises
4) Validates the math/results (theorems/propositions), revises
5) Stress-tests managerial insights, revises
6) Runs >=2 refinement rounds and stops when stable
7) Returns a polished paper + change log

Requirements
------------
pip install openai>=1.0.0
export OPENAI_API_KEY="..."

Run
---
python or_paper_agent.py

Notes
-----
- Uses OpenAI Responses API with Structured Outputs (JSON Schema) for reliability.
- If you hit truncation, increase MAX_OUTPUT_TOKENS (env var) or reduce verbosity.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


# -----------------------------
# JSON schema helpers
# -----------------------------

def _strict_object(properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": required,
    }


def _string(min_len: int = 1) -> Dict[str, Any]:
    return {"type": "string", "minLength": min_len}


def _array(items: Dict[str, Any], min_items: int = 0) -> Dict[str, Any]:
    return {"type": "array", "items": items, "minItems": min_items}


def _enum(values: List[str]) -> Dict[str, Any]:
    return {"type": "string", "enum": values}


# -----------------------------
# Schemas for each step
# -----------------------------

FRAMING_SCHEMA = _strict_object(
    properties={
        "topic": _string(),
        "operational_setting": _string(),
        "decision_maker": _string(),
        "objective": _string(),
        "why_nontrivial_llm_scale": _string(),
        "key_assumptions": _array(_string(), min_items=5),
        "scope_and_boundaries": _string(),
    },
    required=[
        "topic",
        "operational_setting",
        "decision_maker",
        "objective",
        "why_nontrivial_llm_scale",
        "key_assumptions",
        "scope_and_boundaries",
    ],
)

PAPER_DRAFT_SCHEMA = _strict_object(
    properties={
        "paper": _strict_object(
            properties={
                "title": _string(),
                "abstract": _string(),
                "introduction": _string(),
                "related_literature": _string(),
                "model": _string(),
                "analysis_results": _string(),
                "numerical_study": _string(),
                "managerial_insights": _string(),
                "limitations_and_future_work": _string(),
            },
            required=[
                "title",
                "abstract",
                "introduction",
                "related_literature",
                "model",
                "analysis_results",
                "numerical_study",
                "managerial_insights",
                "limitations_and_future_work",
            ],
        )
    },
    required=["paper"],
)

MODEL_CRITIQUE_SCHEMA = _strict_object(
    properties={
        "model_critique": _strict_object(
            properties={
                "major_issues": _array(_string(), min_items=0),
                "minor_issues": _array(_string(), min_items=0),
                "missing_elements": _array(_string(), min_items=0),
                "degeneracies_or_edge_cases": _array(_string(), min_items=0),
                "realism_vs_tractability_tradeoffs": _string(),
                "proposed_fixes": _array(_string(), min_items=1),
                "revise_needed": _enum(["yes", "no"]),
            },
            required=[
                "major_issues",
                "minor_issues",
                "missing_elements",
                "degeneracies_or_edge_cases",
                "realism_vs_tractability_tradeoffs",
                "proposed_fixes",
                "revise_needed",
            ],
        )
    },
    required=["model_critique"],
)

MATH_VALIDATION_SCHEMA = _strict_object(
    properties={
        "math_validation": _strict_object(
            properties={
                "claimed_results_inventory": _array(
                    _strict_object(
                        properties={
                            "label": _string(),  # e.g., "Proposition 1"
                            "statement_summary": _string(),
                            "status": _enum(["valid", "needs tightening", "incorrect", "insufficient justification"]),
                            "issues_found": _array(_string(), min_items=0),
                            "fix": _string(),
                            "conditions_to_add": _array(_string(), min_items=0),
                        },
                        required=[
                            "label",
                            "statement_summary",
                            "status",
                            "issues_found",
                            "fix",
                            "conditions_to_add",
                        ],
                    ),
                    min_items=1,
                ),
                "global_consistency_checks": _array(_string(), min_items=1),
                "revise_needed": _enum(["yes", "no"]),
            },
            required=["claimed_results_inventory", "global_consistency_checks", "revise_needed"],
        )
    },
    required=["math_validation"],
)

INSIGHTS_CRITIQUE_SCHEMA = _strict_object(
    properties={
        "insights_critique": _strict_object(
            properties={
                "are_insights_non_obvious": _enum(["yes", "no"]),
                "are_insights_actionable": _enum(["yes", "no"]),
                "policy_levers_identified": _array(_string(), min_items=1),
                "weak_or_generic_points": _array(_string(), min_items=0),
                "missing_managerial_angles": _array(_string(), min_items=0),
                "proposed_improvements": _array(_string(), min_items=1),
                "revise_needed": _enum(["yes", "no"]),
            },
            required=[
                "are_insights_non_obvious",
                "are_insights_actionable",
                "policy_levers_identified",
                "weak_or_generic_points",
                "missing_managerial_angles",
                "proposed_improvements",
                "revise_needed",
            ],
        )
    },
    required=["insights_critique"],
)

REVISION_SCHEMA = _strict_object(
    properties={
        "revised_paper": PAPER_DRAFT_SCHEMA["properties"]["paper"],  # same structure
        "change_log": _array(
            _strict_object(
                properties={
                    "change": _string(),
                    "why": _string(),
                    "where": _string(),
                },
                required=["change", "why", "where"],
            ),
            min_items=2,
        ),
    },
    required=["revised_paper", "change_log"],
)

STOP_CHECK_SCHEMA = _strict_object(
    properties={
        "stop_check": _strict_object(
            properties={
                "model_ok": _enum(["yes", "no"]),
                "math_ok": _enum(["yes", "no"]),
                "insights_ok": _enum(["yes", "no"]),
                "remaining_risks": _array(_string(), min_items=0),
                "recommend_stop": _enum(["yes", "no"]),
                "reasoning": _string(),
            },
            required=["model_ok", "math_ok", "insights_ok", "remaining_risks", "recommend_stop", "reasoning"],
        )
    },
    required=["stop_check"],
)

FINAL_OUTPUT_SCHEMA = _strict_object(
    properties={
        "final_paper": PAPER_DRAFT_SCHEMA["properties"]["paper"],
        "iteration_summaries": _array(
            _strict_object(
                properties={
                    "round": {"type": "integer", "minimum": 1},
                    "what_was_fixed": _array(_string(), min_items=1),
                    "net_effect": _string(),
                },
                required=["round", "what_was_fixed", "net_effect"],
            ),
            min_items=2,
        ),
        "final_risk_notes": _array(_string(), min_items=0),
    },
    required=["final_paper", "iteration_summaries", "final_risk_notes"],
)


# -----------------------------
# Agent
# -----------------------------

@dataclass
class ORMSPaperAgent:
    model: str = "gpt-4.1"
    temperature: float = 0.2
    max_output_tokens: int = 7000

    max_rounds: int = 5          # hard cap
    min_rounds: int = 2          # per spec
    client: OpenAI = field(default_factory=OpenAI)

    trace: List[Tuple[str, Any]] = field(default_factory=list)

    def _call_json(
        self,
        *,
        system_instructions: str,
        user_prompt: str,
        schema: Dict[str, Any],
        previous_response_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str]:
        resp = self.client.responses.create(
            model=self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            previous_response_id=previous_response_id,
            input=[
                {"role": "system", "content": system_instructions},
                {"role": "user", "content": user_prompt},
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "structured_output",
                    "schema": schema,
                    "strict": True,
                }
            },
        )

        raw = getattr(resp, "output_text", None)
        if not raw:
            raise RuntimeError("Empty output_text from model.")

        # Detect truncation early (Responses API can mark incomplete)
        if getattr(resp, "incomplete_details", None):
            raise RuntimeError(
                f"Model output truncated/incomplete: {resp.incomplete_details}. "
                f"Increase max_output_tokens (current={self.max_output_tokens})."
            )

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            tail = raw[-600:] if isinstance(raw, str) else str(raw)[-600:]
            raise RuntimeError(
                "Model returned invalid JSON (often due to truncation). "
                f"Increase max_output_tokens. Tail:\n{tail}"
            ) from e

        return parsed, resp.id

    def run(self, topic: str) -> Dict[str, Any]:
        system = (
            "You are a senior Operations Research (OR) and Management Science (MS) researcher "
            "with publication experience in top-tier journals (Management Science, Operations Research, MSOM). "
            "You specialize in rigorous mathematical modeling, stochastic systems, optimization, and "
            "data-driven decision models for modern AI/LLM business systems.\n\n"
            "Hard constraints:\n"
            "- Rigor, realism, and correctness > length.\n"
            "- Use an OR-style paper structure (Intro, Related Lit, Model, Analysis/Results, Numerical/Simulation, Managerial Insights, Limitations).\n"
            "- Do NOT fabricate citations. Discuss literature streams conceptually.\n"
            "- If uncertain, state assumptions explicitly.\n"
            "- Be concrete and grounded in real AI company operations.\n"
        )

        # Step 1 — Problem framing
        step1 = (
            f"Step 1 — Problem Framing\n\n"
            f"User-selected research topic:\n{topic}\n\n"
            "Produce a crisp framing:\n"
            "- Operational setting\n"
            "- Decision maker\n"
            "- Economic/operational objective\n"
            "- Why nontrivial at LLM scale\n"
            "- Key modeling assumptions (explicit list)\n"
            "- Scope/boundaries (what is in vs out)\n"
        )
        framing, rid1 = self._call_json(system_instructions=system, user_prompt=step1, schema=FRAMING_SCHEMA)
        self.trace.append(("framing", framing))

        # Step 2 — Draft paper
        step2 = (
            "Step 2 — OR-Style Paper Draft\n\n"
            "Write a structured OR/MS paper with required sections:\n"
            "1) Title + Abstract\n"
            "2) Introduction (motivation, research question, bullet contributions)\n"
            "3) Related Literature (streams only; no fake citations)\n"
            "4) Model (decision vars, states if needed, objective, constraints, timing/info, uncertainty, justification)\n"
            "5) Analysis / Results (structural properties; theorems/propositions with proof sketches; comparative statics; algorithm if applicable)\n"
            "6) Numerical Study / Simulation (what varies; what is tested; patterns)\n"
            "7) Managerial Insights (actionable, non-obvious, tied to levers)\n"
            "8) Limitations and Future Work\n\n"
            "Use clear notation and keep the model parsimonious but powerful."
        )
        paper0, rid2 = self._call_json(
            system_instructions=system,
            user_prompt=step2,
            schema=PAPER_DRAFT_SCHEMA,
            previous_response_id=rid1,
        )
        self.trace.append(("paper_draft_round0", paper0))

        # Iterative refinement loop (>=2 rounds)
        iteration_summaries: List[Dict[str, Any]] = []
        prev_rid = rid2
        current_paper = paper0["paper"]

        for r in range(1, self.max_rounds + 1):
            # Step 3 — Model critique
            step3 = (
                f"Step 3 — Rigorous Self-Critique (Modeling) [Round {r}]\n\n"
                "Critically evaluate the model formulation using OR standards. Check:\n"
                "- unrealistic assumptions\n"
                "- missing constraints\n"
                "- incorrect objective specification\n"
                "- hidden degeneracies\n"
                "- tractability vs realism tradeoffs\n"
                "- identifiability issues\n"
                "- scalability concerns\n"
                "- edge-case failures\n\n"
                "Be harsh and specific. Propose fixes. Indicate if revision is needed."
            )
            model_crit, rid3 = self._call_json(
                system_instructions=system,
                user_prompt=step3,
                schema=MODEL_CRITIQUE_SCHEMA,
                previous_response_id=prev_rid,
            )
            self.trace.append((f"model_critique_round{r}", model_crit))

            # Step 4 — Math validation
            step4 = (
                f"Step 4 — Mathematical Validation [Round {r}]\n\n"
                "Audit all analytical results (theorems/propositions/comparative statics).\n"
                "For each claimed result:\n"
                "- verify logical correctness\n"
                "- check boundary cases\n"
                "- check monotonicity claims\n"
                "- check comparative statics validity\n"
                "- check consistency with objective\n"
                "- flag unjustified steps\n\n"
                "If issues exist: fix math, restate results, tighten conditions. Do NOT assume correctness."
            )
            math_val, rid4 = self._call_json(
                system_instructions=system,
                user_prompt=step4,
                schema=MATH_VALIDATION_SCHEMA,
                previous_response_id=rid3,
            )
            self.trace.append((f"math_validation_round{r}", math_val))

            # Step 5 — Insights stress test
            step5 = (
                f"Step 5 — Managerial Insight Stress Test [Round {r}]\n\n"
                "Evaluate whether the paper delivers real decision value.\n"
                "Check:\n"
                "- Are insights non-obvious?\n"
                "- Are they actionable for AI firms?\n"
                "- Do they depend on model primitives?\n"
                "- Are there clear policy levers?\n"
                "- Would a VP/Head of Infra care?\n\n"
                "If weak: strengthen interpretation, add sharper prescriptions, connect to real AI operations."
            )
            ins_crit, rid5 = self._call_json(
                system_instructions=system,
                user_prompt=step5,
                schema=INSIGHTS_CRITIQUE_SCHEMA,
                previous_response_id=rid4,
            )
            self.trace.append((f"insights_critique_round{r}", ins_crit))

            # Apply revisions (single consolidated revision step)
            step_rev = (
                f"Revision Step [Round {r}]\n\n"
                "Revise the paper to address the critiques from Steps 3–5.\n"
                "Requirements:\n"
                "- Fix modeling weaknesses; adjust assumptions/constraints/objective/timing.\n"
                "- Fix or tighten any incorrect/weak results; restate propositions; add conditions.\n"
                "- Strengthen managerial insights to be actionable and non-generic.\n"
                "- Keep notation consistent across sections.\n\n"
                "Return the full revised paper plus a concise change log (what, why, where)."
            )
            revised, rid6 = self._call_json(
                system_instructions=system,
                user_prompt=step_rev,
                schema=REVISION_SCHEMA,
                previous_response_id=rid5,
            )
            self.trace.append((f"revision_round{r}", revised))
            current_paper = revised["revised_paper"]

            # Stop-check
            step_stop = (
                f"Stop Check [Round {r}]\n\n"
                "Decide whether to stop iterating.\n"
                "Criteria to stop:\n"
                "- no major modeling flaws remain\n"
                "- results internally consistent and mathematically justified (with conditions as needed)\n"
                "- managerial insights are decision-relevant and non-obvious\n\n"
                "If any are 'no', recommend continue and list remaining risks."
            )
            stop_check, rid7 = self._call_json(
                system_instructions=system,
                user_prompt=step_stop,
                schema=STOP_CHECK_SCHEMA,
                previous_response_id=rid6,
            )
            self.trace.append((f"stop_check_round{r}", stop_check))

            # record iteration summary
            iteration_summaries.append(
                {
                    "round": r,
                    "what_was_fixed": [c["change"] for c in revised["change_log"]],
                    "net_effect": stop_check["stop_check"]["reasoning"],
                }
            )

            prev_rid = rid7

            # enforce at least min_rounds, then allow stop
            if r >= self.min_rounds and stop_check["stop_check"]["recommend_stop"] == "yes":
                break

        # Step 7 — Final output (polished)
        final_prompt = (
            "Step 7 — Final Output\n\n"
            "Return the polished OR-style paper with clean structure, corrected model, validated results, "
            "and strengthened managerial insights.\n"
            "Also include a brief summary of improvements across iterations and any remaining risk notes.\n"
        )
        final, rid_final = self._call_json(
            system_instructions=system,
            user_prompt=final_prompt,
            schema=FINAL_OUTPUT_SCHEMA,
            previous_response_id=prev_rid,
        )
        self.trace.append(("final_output", final))

        save_json(framing, paper0, model_crit, math_val, ins_crit, revised, current_paper, stop_check)

        return {
            "framing": framing,
            "initial_draft": paper0,
            "iterations": iteration_summaries,
            "final": final,
            "response_ids": {
                "step1": rid1,
                "step2": rid2,
                "final": rid_final,
            },
        }

def save_json(framing, paper0, model_crit, math_val, ins_crit, revised, current_paper, stop_check):
    from pathlib import Path
    import json

    # ---------------- SAVE ROUND ARTIFACTS ----------------
    output_dir = Path(r"C:\Users\LENOVO\Desktop\research_agent")
    output_dir.mkdir(parents=True, exist_ok=True)

    round_file = output_dir / f"paper_agent_round_{r}.json"

    round_payload = {
        "framing": framing,
        "paper0": paper0,
        "model_crit": model_crit,
        "math_val": math_val,
        "ins_crit": ins_crit,
        "revised": revised,
        "current_paper": current_paper,
        "stop_check": stop_check,
    }

    with open(round_file, "w", encoding="utf-8") as f:
        json.dump(round_payload, f, indent=2, ensure_ascii=False)

    print(f"Saved round {r} artifacts to: {round_file}")

def main() -> None:
    # You can pass the topic via env var or edit below.
    from pathlib import Path
    import json
    # Load the saved research topics file
    json_path = Path(r"C:\Users\LENOVO\Desktop\research_agent\research_agent_output.json")
    if not json_path.exists():
        raise FileNotFoundError(f"Could not find file: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        saved_data = json.load(f)
    TARGET_TITLE = "Queueing-coupled model routing with delayed business-value feedback and escalation budgets"
    # Extract final topics list
    final_topics = saved_data.get("final", {}).get("final_topics", [])
    # Find the matching topic
    match = next(
        (t for t in final_topics if t.get("title", "").strip() == TARGET_TITLE),
        None,
    )
    if match is None:
        available = [t.get("title", "") for t in final_topics]
        raise ValueError(
            f"Target topic not found.\nLooking for: {TARGET_TITLE}\n"
            f"Available titles:\n- " + "\n- ".join(available)
        )

    # Use the matched topic as the research topic input
    topic = f"""
    Selected final topic (use ALL details below as ground truth context unless you explicitly revise an assumption):

    Title:
    {match['title']}

    Real-world context:
    {match['real_world_context']}

    Best OR/MS methodology:
    {match['best_orms_methodology']}

    Mathematical formulation sketch:
    {match['mathematical_formulation_sketch']}

    Why literature likely does NOT fully solve it:
    {match['why_literature_not_fully_solves']}

    Potential research impact:
    {match['potential_research_impact']}

    Assumptions if uncertain:
    {match['assumptions_if_uncertain']}
    """.strip()
    if not topic:
        topic = "Multi-tenant LLM inference capacity allocation with SLA tiers and quality degradation controls"

    agent = ORMSPaperAgent(
        model=os.getenv("OPENAI_MODEL", "gpt-5.2"),
        temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.2")),
        max_output_tokens=int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "7000")),
        max_rounds=int(os.getenv("MAX_ROUNDS", "5")),
        min_rounds=int(os.getenv("MIN_ROUNDS", "2")),
    )

    out = agent.run(topic=topic)

    # Print final paper to stdout
    print(json.dumps(out["final"], indent=2, ensure_ascii=False))

    # Optional: save to file (set OUTPUT_JSON_PATH to enable)
    path = os.getenv("OUTPUT_JSON_PATH", "").strip()
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\nSaved full run artifact to: {path}")


if __name__ == "__main__":
    main()
