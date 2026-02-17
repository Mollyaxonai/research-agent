"""
LLM Research-Agent for OR/MS x AI Business Models (OpenAI Responses API)

What it does
------------
Runs a 6-step pipeline to identify *novel, real-world* OR/MS research problems arising from
modern AI (LLM-scale) company business models:

1) Methodology mapping (OR/MS methods + decision structures)
2) AI business model opportunity scan (concrete operational/econ pain points)
3) Candidate problem generation (decision vars, uncertainty, formulations, insufficiency)
4) Self-critique filter (validity, OR/MS suitability, novelty)
5) Iterative refinement (>=2 rounds, document improvements)
6) Final vetted topics (title, context, best method, formulation sketch, novelty, impact)

Prereqs
-------
pip install openai>=1.0.0

Set env var:
export OPENAI_API_KEY="..."

Run
---
python research_agent.py

Notes
-----
- Uses OpenAI Responses API with Structured Outputs (JSON Schema).
- You can swap models (e.g., "gpt-4.1", "gpt-5", "o4-mini", etc.) depending on availability.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


# -----------------------------
# JSON-Schema helpers
# -----------------------------

def _strict_object_schema(properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": required,
    }


def _string(min_len: int = 1) -> Dict[str, Any]:
    return {"type": "string", "minLength": min_len}


def _array(items_schema: Dict[str, Any], min_items: int = 0) -> Dict[str, Any]:
    return {"type": "array", "items": items_schema, "minItems": min_items}


def _enum(values: List[str]) -> Dict[str, Any]:
    return {"type": "string", "enum": values}


# -----------------------------
# Agent output schemas
# -----------------------------

METHODOLOGY_SCHEMA = _strict_object_schema(
    properties={
        "methodologies": _array(
            _strict_object_schema(
                properties={
                    "name": _string(),
                    "core_decision_structure": _string(),
                    "typical_assumptions": _string(),
                    "problem_types_fit": _string(),
                    "canonical_formulations": _string(),
                },
                required=[
                    "name",
                    "core_decision_structure",
                    "typical_assumptions",
                    "problem_types_fit",
                    "canonical_formulations",
                ],
            ),
            min_items=8,
        )
    },
    required=["methodologies"],
)

OPPORTUNITY_SCHEMA = _strict_object_schema(
    properties={
        "opportunities": _array(
            _strict_object_schema(
                properties={
                    "area": _string(),
                    "concrete_problem_examples": _array(_string(), min_items=2),
                    "why_it_is_new_for_llm_scale": _string(),
                    "decision_friction_today": _string(),
                    "data_signals_firms_likely_have": _array(_string(), min_items=2),
                },
                required=[
                    "area",
                    "concrete_problem_examples",
                    "why_it_is_new_for_llm_scale",
                    "decision_friction_today",
                    "data_signals_firms_likely_have",
                ],
            ),
            min_items=6,
        )
    },
    required=["opportunities"],
)

CANDIDATES_SCHEMA = _strict_object_schema(
    properties={
        "candidates": _array(
            _strict_object_schema(
                properties={
                    "title": _string(),
                    "real_world_motivation": _string(),
                    "decision_variables": _array(_string(), min_items=2),
                    "uncertainty_sources": _array(_string(), min_items=1),
                    "natural_orms_formulation": _string(),
                    "why_existing_formulations_insufficient": _string(),
                    "likely_best_methodologies": _array(_string(), min_items=1),
                },
                required=[
                    "title",
                    "real_world_motivation",
                    "decision_variables",
                    "uncertainty_sources",
                    "natural_orms_formulation",
                    "why_existing_formulations_insufficient",
                    "likely_best_methodologies",
                ],
            ),
            min_items=10,
        )
    },
    required=["candidates"],
)

CRITIQUE_SCHEMA = _strict_object_schema(
    properties={
        "critiques": _array(
            _strict_object_schema(
                properties={
                    "title": _string(),
                    "real_world_validity": _strict_object_schema(
                        properties={
                            "verdict": _enum(["pass", "fail"]),
                            "reasoning": _string(),
                            "evidence_or_plausibility": _string(),
                        },
                        required=["verdict", "reasoning", "evidence_or_plausibility"],
                    ),
                    "orms_suitability": _strict_object_schema(
                        properties={
                            "verdict": _enum(["pass", "fail"]),
                            "reasoning": _string(),
                            "mapping_to_frameworks": _string(),
                        },
                        required=["verdict", "reasoning", "mapping_to_frameworks"],
                    ),
                    "novelty_check": _strict_object_schema(
                        properties={
                            "status": _enum(["fully studied", "partially studied w/ new twist", "genuinely new"]),
                            "reasoning": _string(),
                            "assumptions_when_uncertain": _string(),
                        },
                        required=["status", "reasoning", "assumptions_when_uncertain"],
                    ),
                    "overall_verdict": _enum(["keep", "drop"]),
                    "fixes_to_make_it_stronger": _array(_string(), min_items=0),
                },
                required=[
                    "title",
                    "real_world_validity",
                    "orms_suitability",
                    "novelty_check",
                    "overall_verdict",
                    "fixes_to_make_it_stronger",
                ],
            ),
            min_items=8,
        )
    },
    required=["critiques"],
)

REFINEMENT_SCHEMA = _strict_object_schema(
    properties={
        "round": {"type": "integer", "minimum": 1, "maximum": 10},
        "removed_titles": _array(_string(), min_items=0),
        "kept_and_improved": _array(
            _strict_object_schema(
                properties={
                    "title": _string(),
                    "what_changed": _string(),
                    "sharpened_formulation": _string(),
                    "strengthened_novelty_argument": _string(),
                    "improved_realism_details": _string(),
                },
                required=[
                    "title",
                    "what_changed",
                    "sharpened_formulation",
                    "strengthened_novelty_argument",
                    "improved_realism_details",
                ],
            ),
            min_items=4,
        ),
    },
    required=["round", "removed_titles", "kept_and_improved"],
)

FINAL_SCHEMA = _strict_object_schema(
    properties={
        "final_topics": _array(
            _strict_object_schema(
                properties={
                    "title": _string(),
                    "real_world_context": _string(),
                    "best_orms_methodology": _string(),
                    "mathematical_formulation_sketch": _string(),
                    "why_literature_not_fully_solves": _string(),
                    "potential_research_impact": _string(),
                    "assumptions_if_uncertain": _string(),
                },
                required=[
                    "title",
                    "real_world_context",
                    "best_orms_methodology",
                    "mathematical_formulation_sketch",
                    "why_literature_not_fully_solves",
                    "potential_research_impact",
                    "assumptions_if_uncertain",
                ],
            ),
            min_items=5,
        )
    },
    required=["final_topics"],
)


# -----------------------------
# Core agent
# -----------------------------

@dataclass
class ORMSAIResearchAgent:
    model: str = "gpt-4.1"
    temperature: float = 0.2
    max_output_tokens: int = 2500
    client: OpenAI = field(default_factory=OpenAI)

    # Optional: keep a compact textual "memory" to reduce context bloat
    traces: List[Tuple[str, Any]] = field(default_factory=list)

    def _call_json(
        self,
        *,
        system_instructions: str,
        user_prompt: str,
        schema: Dict[str, Any],
        previous_response_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """
        Calls OpenAI Responses API and forces a strict JSON output matching `schema`.
        Returns (parsed_json, response_id).
        """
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

        # The Python SDK exposes resp.output_text as aggregated text.
        raw = getattr(resp, "output_text", None)
        if not raw:
            # Fallback: try to locate any text content in output array
            raw = json.dumps(resp.model_dump(), ensure_ascii=False)

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                "Model did not return valid JSON. Consider lowering temperature or increasing max_output_tokens.\n"
                f"Raw output:\n{raw[:2000]}"
            ) from e

        return parsed, resp.id

    def run(self) -> Dict[str, Any]:
        system = (
            "You are an expert research agent at the intersection of Operations Research (OR), "
            "Management Science (MS), and AI economics/business models.\n\n"
            "Goal: Systematically identify *novel, real-world* research problems arising from AI company "
            "business models that can be addressed using traditional OR/MS methodologies.\n\n"
            "Hard constraints:\n"
            "- Be concrete and decision-driven.\n"
            "- Focus on LLM-scale / AI-native business models (token billing, routing, multi-tenant serving, GPU capacity, RLHF supply, etc.).\n"
            "- Prefer underexplored problems; avoid generic cloud pricing / classic revenue management tropes.\n"
            "- If novelty is uncertain, explicitly state assumptions.\n"
            "- Reject speculative / purely academic ideas.\n"
        )

        # Step 1 — Methodology Mapping
        step1_prompt = (
            "Step 1 — Methodology Mapping\n\n"
            "Create a comprehensive but structured list of major OR/MS methodologies, including (at least):\n"
            "- Dynamic programming\n"
            "- Stochastic optimization\n"
            "- Online learning / bandits\n"
            "- Queueing theory\n"
            "- Game theory\n"
            "- Mechanism design\n"
            "- Inventory theory\n"
            "- Network optimization\n"
            "- Robust optimization\n"
            "- Simulation optimization\n"
            "- Revenue management\n\n"
            "For each methodology, summarize:\n"
            "1) Core decision structure\n"
            "2) Typical assumptions\n"
            "3) Types of problems it solves well\n"
            "4) Canonical formulations\n"
        )
        meth, rid1 = self._call_json(system_instructions=system, user_prompt=step1_prompt, schema=METHODOLOGY_SCHEMA)
        self.traces.append(("methodologies", meth))

        # Step 2 — Opportunity Scan
        step2_prompt = (
            "Step 2 — AI Business Model Opportunity Scan\n\n"
            "Identify concrete, real operational or economic problems emerging in modern AI companies "
            "(LLM providers, AI SaaS firms, model marketplaces, inference providers).\n\n"
            "Explore areas like:\n"
            "- AI model pricing and packaging\n"
            "- Inference capacity allocation\n"
            "- GPU scheduling and provisioning\n"
            "- Token-based billing\n"
            "- Multi-tenant LLM serving\n"
            "- RLHF data acquisition\n"
            "- API rate limiting and SLAs\n"
            "- Morouting\n"
            "- AI agent markdel selection/etplaces\n"
            "- Fine-tuning resource allocation\n\n"
            "Output: a list of opportunity areas with concrete examples and why they are new at LLM scale."
        )
        opp, rid2 = self._call_json(
            system_instructions=system,
            user_prompt=step2_prompt,
            schema=OPPORTUNITY_SCHEMA,
            previous_response_id=rid1,
        )
        self.traces.append(("opportunities", opp))

        # Step 3 — Candidate Problem Generation
        step3_prompt = (
            "Step 3 — Candidate Problem Generation\n\n"
            "Generate an initial list of candidate research problems grounded in Step 2.\n\n"
            "For each candidate, specify:\n"
            "- Problem title\n"
            "- Real-world motivation\n"
            "- Decision variables\n"
            "- Uncertainty sources\n"
            "- Natural OR/MS formulation\n"
            "- Why existing formulations are insufficient/incomplete (LLM-scale twist)\n"
            "- Likely best OR/MS methodologies\n\n"
            "Important: Prefer problems that appear underexplored or newly emerging due to LLM-scale systems.\n"
        )
        cands, rid3 = self._call_json(
            system_instructions=system,
            user_prompt=step3_prompt,
            schema=CANDIDATES_SCHEMA,
            previous_response_id=rid2,
        )
        self.traces.append(("candidates_initial", cands))

        # Step 4 — Self-Critique Filter
        step4_prompt = (
            "Step 4 — Self-Critique Filter\n\n"
            "For EACH candidate, critique along:\n"
            "(i) Real-World Validity: genuine operational/economic problem AI companies face; evidence/plausibility.\n"
            "(ii) OR/MS Suitability: clear mapping to classical OR/MS; OR/MS adds real value.\n"
            "(iii) Novelty Check: fully studied vs partially studied w/ new twist vs genuinely new.\n\n" # studied under OR
            "Then produce an overall verdict: keep or drop.\n"
            "Reject speculative, OR/MS-weak, or clearly well-covered problems.\n"
        )
        crit, rid4 = self._call_json(
            system_instructions=system,
            user_prompt=step4_prompt,
            schema=CRITIQUE_SCHEMA,
            previous_response_id=rid3,
        )
        self.traces.append(("critiques_round0", crit))

        # Step 5 — Iterative Refinement (two rounds)
        # Round 1
        step5_r1_prompt = (
            "Step 5 — Iterative Refinement (Round 1)\n\n"
            "Using your critiques:\n"
            "- Remove weak candidates.\n"
            "- Sharpen formulations for kept ones.\n"
            "- Increase realism (operational details, constraints, metrics used by firms).\n" # learnt from Daniel Khun
            "- Strengthen novelty arguments (what exactly is new vs classic literature).\n"
            "- Improve OR/MS mapping.\n\n"
            "Document briefly what was improved in this round.\n"
        )
        ref1, rid5 = self._call_json(
            system_instructions=system,
            user_prompt=step5_r1_prompt,
            schema=REFINEMENT_SCHEMA,
            previous_response_id=rid4,
        )
        self.traces.append(("refinement_round1", ref1))

        # Round 2
        step5_r2_prompt = (
            "Step 5 — Iterative Refinement (Round 2)\n\n"
            "Perform a second refinement pass:\n"
            "- Remove any remaining weak items.\n"
            "- Tighten decision variables, uncertainties, and constraints.\n"
            "- Make the OR/MS formulation sketch more explicit.\n"
            "- Make the novelty claim more defensible; state assumptions if uncertain.\n\n"
            "Document what improved in this round.\n"
        )
        ref2, rid6 = self._call_json(
            system_instructions=system,
            user_prompt=step5_r2_prompt,
            schema=REFINEMENT_SCHEMA,
            previous_response_id=rid5,
        )
        self.traces.append(("refinement_round2", ref2))

        # Step 6 — Final Output
        step6_prompt = (
            "Step 6 — Final Output\n\n"
            "Return the final vetted research topics that pass:\n"
            "1) Real-world validity\n"
            "2) OR/MS suitability\n"
            "3) Novelty (or a clearly articulated new twist)\n\n"
            "For each final topic provide:\n"
            "- Problem title\n"
            "- Real-world context\n"
            "- OR/MS methodology best suited\n"
            "- Mathematical formulation sketch\n"
            "- Why existing literature likely does NOT fully solve it\n"
            "- Potential research impact\n"
            "- Assumptions if uncertain about novelty\n\n"
            "Quality requirements:\n"
            "- Be concrete, not vague.\n"
            "- Avoid generic ideas already common in cloud pricing / classic RM.\n"
            "- Prioritize problems specific to LLM-scale or AI-native business models.\n"
        )
        final, rid7 = self._call_json(
            system_instructions=system,
            user_prompt=step6_prompt,
            schema=FINAL_SCHEMA,
            previous_response_id=rid6,
        )
        self.traces.append(("final", final))

        return {
            "step1_methodologies": meth,
            "step2_opportunities": opp,
            "step3_candidates": cands,
            "step4_critiques": crit,
            "step5_refinement_round1": ref1,
            "step5_refinement_round2": ref2,
            "step6_final": final,
            "response_ids": {
                "step1": rid1,
                "step2": rid2,
                "step3": rid3,
                "step4": rid4,
                "ref1": rid5,
                "ref2": rid6,
                "final": rid7,
            },
        }


def main() -> None:
    model = os.getenv("OPENAI_MODEL", "gpt-5.2")
    agent = ORMSAIResearchAgent(
        model=model,
        temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.2")),
        max_output_tokens=int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "6000")),
    )

    result = agent.run()
    print(json.dumps(result["step6_final"], indent=2, ensure_ascii=False))

    # Uncomment to dump the full pipeline artifacts:
    # print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

    # import json
    # from pathlib import Path

    # # Windows path (raw string recommended)
    # output_dir = Path(r"C:\Users\LENOVO\Desktop\research_agent")
    # output_dir.mkdir(parents=True, exist_ok=True)

    # output_file = output_dir / "research_agent_output.json"

    # # Collect the pieces you requested
    # to_save = {
    #     "cands": cands,
    #     "crit": crit,
    #     "ref1": ref1,
    #     "ref2": ref2,
    # }

    # # Write JSON
    # with open(output_file, "w", encoding="utf-8") as f:
    #     json.dump(to_save, f, indent=2, ensure_ascii=False)

    # print(f"Saved results to: {output_file}")