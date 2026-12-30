import pytest
from agno.db.in_memory import InMemoryDb
from agno.models.openai import OpenAIChat

from rule_proof.agents.rule_expert import (
    RULE_EXPERT_PROMPT,
    _build_search_rulebook_tool,
    build_rule_expert_agent,
)
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit
from rule_proof.settings import RuleExpertSettings


def _hit() -> SearchHit:
    return SearchHit(
        chunk_id=1,
        doc_id="doc",
        page_start=33,
        page_end=33,
        title="2026 NFL Rulebook",
        source_file="rulebook.pdf",
        source_path="/tmp/rulebook.pdf",
        text="A catch requires control and two feet down.",
        relevance_score=0.9,
    )


class FakeRetrieval:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.hits: list[SearchHit] = [_hit()]

    def query(self, query: str) -> list[SearchHit]:
        self.queries.append(query)
        return self.hits


def test_rule_expert_agent_wires_retrieval_tool_and_chat_memory() -> None:
    retrieval = FakeRetrieval()
    agent = build_rule_expert_agent(
        OpenAIChat(id="test/model", api_key="key"),
        retrieval=retrieval,  # type: ignore[arg-type]
        db=InMemoryDb(),
        settings=RuleExpertSettings(
            _env_file=None,
            tool_call_limit=5,
            num_history_runs=4,
        ),
    )

    assert "search_rulebook" in RULE_EXPERT_PROMPT
    assert agent.id == "rule-expert"
    assert agent.name == "rule_expert"
    assert agent.add_history_to_context is True
    assert agent.tool_call_limit == 5
    assert agent.num_history_runs == 4
    assert isinstance(agent.db, InMemoryDb)


def test_search_rulebook_tool_formats_context_and_handles_empty_results() -> None:
    retrieval = FakeRetrieval()
    tool = _build_search_rulebook_tool(retrieval)  # type: ignore[arg-type]

    result = tool("catch rules")
    assert retrieval.queries == ["catch rules"]
    assert result == format_context([_hit()])

    retrieval.hits = []
    assert tool("unknown rule") == "No relevant rulebook passages were found."
    with pytest.raises(ValueError, match="query must not be empty"):
        tool("   ")
