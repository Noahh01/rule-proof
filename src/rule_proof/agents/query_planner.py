from agno.agent import Agent
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipRuleQueries
from rule_proof.agents.runtime import coerce_model

QUERY_PLANNER_SYSTEM_PROMPT = (
    "You are a football rules research planner. Given CLIP FACTS and USER QUESTION, "
    "write 1-3 targeted rulebook search queries to retrieve the official rules needed "
    "to answer the question. Base queries on what visibly happened and the question, "
    "using official football rule terminology. Consider both sides of the ball and "
    "multiple candidate fouls suggested by the facts (such as pass interference, "
    "illegal contact, holding, unnecessary roughness, helmet contact, or defenseless "
    "receiver), plus relevant legal/incidental-contact exceptions. Do not assume the "
    "foul named in the question applies. Do not decide a verdict, cite pages, or invent "
    "facts. Return JSON with a queries list."
)


def build_query_planner_agent(model: OpenAIChat) -> Agent:
    """Build the Agno rule-query planner agent.

    Args:
        model: Agno chat model used for query planning.

    Returns:
        Configured Agno agent with structured rule-query output.
    """
    return Agent(
        name="clip_query_planner",
        model=model,
        instructions=[QUERY_PLANNER_SYSTEM_PROMPT],
        output_schema=ClipRuleQueries,
        telemetry=False,
    )


def run_query_planner(agent: Agent, facts: str, question: str) -> list[str]:
    """Run the query planner agent and return cleaned rulebook queries.

    Args:
        agent: Agno query planner agent.
        facts: Observed clip facts.
        question: User's question about the clip.

    Returns:
        Up to three unique, non-empty rulebook search queries.

    Raises:
        RuntimeError: If the agent returns no queries or invalid output.
    """
    user_prompt = f"CLIP FACTS:\n{facts}\n\nUSER QUESTION:\n{question}"
    response = agent.run(input=user_prompt)
    plan = coerce_model(response.content, ClipRuleQueries, "rule queries")
    queries = list(dict.fromkeys(query.strip() for query in plan.queries if query.strip()))
    if not queries:
        raise RuntimeError("LLM returned no rule queries")
    return queries[:3]
