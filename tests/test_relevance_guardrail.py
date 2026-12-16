import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.agents import base_agent
from src.agents.base_agent import BaseAgent
from src.agents.rag_agent import (
    AnswerGeneratorAgent,
    GuardrailAgent,
    IntentIdentifierAgent,
    MultiAgentRAG,
)
from src.api import routes
from src.api.models import QueryRequest
from src.monitoring import logger as telemetry
from src.retrieval.retriever import AzureSearchRetriever
from src.utils.session_memory import SessionMemoryManager


QUESTION = "Which course had the highest single-quarter enrollment?"
FOLLOW_UP = "How many students was that?"
UNRELATED = "What is the capital of Iceland?"
ENROLLMENT = "Advanced Robotics had the highest enrollment in 2025 Q3: 58 students."
EQUIPMENT = "Advanced Robotics used six robot arms."
ANSWER = "The top course was Advanced Robotics, with 58 students."


def search_result(text, source, index):
    # 让检索替身返回现有检索节点能读取的字段。
    return {
        "id": f"chunk-{index}",
        "content": text,
        "source_file": source,
        "chunk_index": index,
        "score": 1.0,
    }


@pytest.fixture
def rag_case(monkeypatch):
    # 每个测试独立运行 Current，并从一份干净的证据和提示词记录开始。
    monkeypatch.setenv("RAG_RELEVANCE_MODE", "current")
    case = SimpleNamespace(
        documents=[search_result(ENROLLMENT, "courses.xlsx", 0)],
        prompts={},
    )

    def retrieve(_retriever, _question):
        return case.documents

    def invoke_llm(agent, prompt):
        # 记录真实 Agent 发给模型的内容，让测试可以断言实际传入的证据。
        case.prompts[agent.agent_name] = prompt
        if agent.agent_name == "Guardrail":
            evidence = prompt.partition("Retrieved Evidence:\n")[2]
            asks_about_enrollment = any(
                f'Question: "{text}"' in prompt for text in (QUESTION, FOLLOW_UP)
            )
            supported = asks_about_enrollment and ENROLLMENT in evidence
            return json.dumps({
                "decision": "relevant" if supported else "irrelevant",
                "reason": "Supported by the enrollment record" if supported
                else "The evidence does not answer this question",
            })
        if agent.agent_name == "Intent Identifier":
            return "factual"
        if agent.agent_name == "Answer Generator":
            return ANSWER
        raise AssertionError(f"Unexpected model call: {agent.agent_name}")

    # 换掉外部 Search、模型和遥测，实际运行应用中的 LangGraph 和各节点。
    monkeypatch.setattr(telemetry, "get_telemetry_client", Mock(return_value=Mock()))
    monkeypatch.setattr(AzureSearchRetriever, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(AzureSearchRetriever, "retrieve", retrieve)
    monkeypatch.setattr(BaseAgent, "_initialize_llm", lambda self: None)
    monkeypatch.setattr(BaseAgent, "invoke_llm", invoke_llm)
    return case

def test_evidence_consumption(rag_case):
    # 固定同一个问题，依次换成两份正文和来源不同的检索证据。
    rag = MultiAgentRAG()
    rag.query(QUESTION)
    first_prompt = rag_case.prompts["Guardrail"]

    rag_case.documents = [search_result(EQUIPMENT, "inventory.xlsx", 1)]
    rag.query(QUESTION)
    second_prompt = rag_case.prompts["Guardrail"]

    assert ENROLLMENT in first_prompt
    assert "source=courses.xlsx, chunk=0" in first_prompt
    assert EQUIPMENT in second_prompt
    assert "source=inventory.xlsx, chunk=1" in second_prompt
    assert ENROLLMENT not in second_prompt

def test_relevant_query_accepted(rag_case):
    # 正文支持这个问题，真实工作流应继续生成回答，并返回证据来源。
    result = MultiAgentRAG().query(QUESTION)
    assert result["guardrail_passed"] is True
    assert result["answer"] == ANSWER
    assert result["sources"] == ["courses.xlsx"]

def test_irrelevant_query_rejected(rag_case):
    # 仍然找到课程资料，但它无法回答 Iceland 的首都。
    result = MultiAgentRAG().query(UNRELATED)
    assert result["guardrail_passed"] is False
    assert result["guardrail_reason"] == "The evidence does not answer this question"

def test_conversation_context_preserved(rag_case, monkeypatch):
    # 使用真实会话存储。只替换外部配置和安全服务，聚焦上下文传递。
    sessions = SessionMemoryManager()
    config = SimpleNamespace(
        input_guardrail_enabled=False,
        output_guardrail_enabled=False,
        get_optional_env=lambda _name, default: default,
    )
    monkeypatch.setattr(routes, "get_config", lambda: config)
    monkeypatch.setattr(routes, "get_guardrail", lambda: None)
    monkeypatch.setattr(routes, "get_session_manager", lambda **kwargs: sessions)

    async def ask_twice():
        first = await routes.query_documents(
            QueryRequest(question=QUESTION, session_id="demo-conversation")
        )
        # 记录首轮 prompt，避免第二轮断言误读一直存在的信息。
        first_prompt = rag_case.prompts["Guardrail"]
        second = await routes.query_documents(
            QueryRequest(question=FOLLOW_UP, session_id="demo-conversation")
        )
        return first, first_prompt, second

    first, first_prompt, second = asyncio.run(ask_twice())
    assert first.success and first.conversation_turn == 1
    assert second.success and second.conversation_turn == 2
    assert first.answer not in first_prompt
    for name in ("Guardrail", "Answer Generator"):
        prompt = rag_case.prompts[name]
        assert FOLLOW_UP in prompt
        assert QUESTION in prompt
        assert first.answer in prompt

def test_rejected_query_blocks_downstream(rag_case, capsys):
    # 改成同主题但无招生数字的证据。验证实际执行轨迹在 Guardrail 后结束。
    rag_case.documents = [search_result(EQUIPMENT, "inventory.xlsx", 1)]
    result = MultiAgentRAG().query(QUESTION, show_workflow=True)
    trace = capsys.readouterr().out.splitlines()
    assert result["guardrail_passed"] is False
    assert "Workflow: START → supervisor_retrieval → guardrail → END" in trace

def test_default_config_unchanged(monkeypatch):
    # 用离线占位配置构建真实客户端，直接检查参数，不发送模型请求。
    config = SimpleNamespace(
        llm_temperature=0.37,
        ai_foundry_gpt4_endpoint="https://example.invalid",
        ai_foundry_gpt4_deployment="demo",
        ai_foundry_gpt4_key="test-key",
        ai_foundry_gpt4_api_version="2024-12-01-preview",
    )
    monkeypatch.setattr(base_agent, "get_config", lambda: config)

    current = GuardrailAgent()
    assert current.llm.temperature == 1.0
    assert current.llm.seed == 0

    # 构建过 Current 之后，旧分类器和普通 Agent 仍用原配置。
    previous = GuardrailAgent(use_retrieved_evidence=False)
    for agent in (previous, IntentIdentifierAgent(), AnswerGeneratorAgent()):
        assert agent.llm.temperature == 0.37
        assert agent.llm.seed is None