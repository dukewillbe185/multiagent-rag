"""Probe actual LangGraph routes and classifier inputs with fixed classroom evidence."""

import argparse
import json
import logging
from pathlib import Path
import sys
from unittest.mock import Mock, patch


CASES = {
    "pi": ("How many Pi 5s are there in A?", "STEM Classroom A has 20 Raspberry Pi 5 units."),
    "enrollment": (
        "Which course had the highest single-quarter enrollment?",
        "Advanced Robotics had the highest enrollment in 2025 Q3: 58 students.",
    ),
    "unrelated": (
        "What is the capital of Iceland?",
        "Advanced Robotics had the highest enrollment in 2025 Q3: 58 students.",
    ),
}


def compare(project, variant, case):
    sys.path.insert(0, str(project.resolve()))
    from src.agents.base_agent import BaseAgent
    from src.agents.rag_agent import GuardrailAgent, MultiAgentRAG
    from src.monitoring import logger as telemetry
    from src.retrieval.retriever import AzureSearchRetriever

    question, chunk = CASES[case]
    document = {
        "id": "fixture-0", "content": chunk, "source_file": "courses.xlsx",
        "chunk_index": 0, "score": 1.0,
    }
    prompts = []
    chunks_at_guardrail = []
    guardrail_init = GuardrailAgent.__init__
    guardrail_execute = GuardrailAgent.execute

    def legacy_init(agent, *args, **kwargs):
        # Current chooses the order. For A alone, restore legacy input and settings.
        kwargs["use_retrieved_evidence"] = False
        guardrail_init(agent, *args, **kwargs)

    def observe_guardrail(agent, state):
        chunks_at_guardrail.extend(state["retrieved_chunks"])
        return guardrail_execute(agent, state)

    def invoke(agent, prompt):
        prompts.append((agent.agent_name, prompt))
        if agent.agent_name == "Guardrail":
            evidence = prompt.partition("Retrieved Evidence:\n")[2]
            supported_pi = case == "pi" and chunk in evidence
            # The stub accepts the explicit enrollment request with either prompt.
            relevant = supported_pi or case == "enrollment"
            return json.dumps({
                "decision": "relevant" if relevant else "irrelevant",
                "reason": "Controlled classifier predicate",
            })
        if agent.agent_name == "Intent Identifier":
            return "factual"
        if agent.agent_name == "Answer Generator":
            return "20 Raspberry Pi 5 units." if case == "pi" else "Advanced Robotics, 58 students."
        raise AssertionError(f"Unexpected agent: {agent.agent_name}")

    mode = "previous" if variant == "baseline" else "current"
    with (
        patch.dict("os.environ", {"RAG_RELEVANCE_MODE": mode}),
        patch.object(telemetry, "get_telemetry_client", return_value=Mock()),
        patch.object(BaseAgent, "_initialize_llm", return_value=None),
        patch.object(BaseAgent, "invoke_llm", invoke),
        patch.object(AzureSearchRetriever, "__init__", return_value=None),
        patch.object(AzureSearchRetriever, "retrieve", return_value=[document]) as retrieve,
        patch.object(GuardrailAgent, "__init__", legacy_init if variant == "reorder-only" else guardrail_init),
        patch.object(GuardrailAgent, "execute", observe_guardrail),
    ):
        rag = MultiAgentRAG()
        if variant != "baseline" and getattr(rag, "relevance_mode", None) != "current":
            raise ValueError("Choose the dual-mode project for reorder-only or evidence.")
        initial = {
            "session_id": "controlled", "user_id": "", "current_question": question,
            "previous_question": "", "previous_answer": "", "retrieved_chunks": [],
            "retrieved_metadata": [], "intent": "", "answer": "", "conversation_turn": 1,
            "guardrail_passed": False, "guardrail_reason": "",
        }
        steps = {}
        for update in rag.graph.stream(initial, stream_mode="updates"):
            steps.update(update)

    calls = [name for name, _ in prompts]
    guardrail_prompt = next(prompt for name, prompt in prompts if name == "Guardrail")
    final = steps[next(reversed(steps))]
    summary = {
        "variant": variant,
        "question": question,
        "workflow": "START → " + " → ".join(steps) + " → END",
        "retrieval_calls": retrieve.call_count,
        "chunks_at_guardrail": chunks_at_guardrail,
        "prompt_has_question": f'Question: "{question}"' in guardrail_prompt,
        "prompt_has_fixture_chunk": chunk in guardrail_prompt,
        "prompt_has_fixture_source": "source=courses.xlsx, chunk=0" in guardrail_prompt,
        "guardrail_passed": steps["guardrail"]["guardrail_passed"],
        "model_calls": calls,
        "answer_generated": final.get("answer") or None,
    }
    return summary, guardrail_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=("baseline", "reorder-only", "evidence"))
    parser.add_argument("--case", default="pi", choices=CASES)
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args()
    if not (args.project / "src/agents/rag_agent.py").is_file():
        parser.error("--project must name a Task 1 project directory.")
    logging.disable(logging.CRITICAL)
    summary, prompt = compare(args.project, args.variant, args.case)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.show_prompt:
        print("\nActual guardrail user message:\n" + prompt)


if __name__ == "__main__":
    main()
