from agno.agent import Agent
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipRuleQueries

CLIP_QUERY_PLANNER_PROMPT = (
    "You are a football rules research planner. Given CLIP FACTS and the user "
    "question below, write 1-3 targeted rulebook search queries to retrieve the "
    "official rules needed to answer the question. Base queries on what visibly "
    "happened and the question, using official football rule terminology. Consider "
    "both sides of the ball and multiple candidate fouls suggested by the facts (such "
    "as pass interference, illegal contact, holding, unnecessary roughness, helmet "
    "contact, or defenseless receiver), plus relevant legal/incidental-contact "
    "exceptions. Do not assume the foul named in the question applies. Do not decide "
    "a verdict, cite pages, or invent facts. Return JSON with a queries list. Use "
    "the question provided in the additional context."
)


def build_clip_query_planner_agent(model: OpenAIChat) -> Agent:
    """Build the Agno rule-query planner agent.

    Args:
        model: Agno chat model used for query planning.

    Returns:
        Configured Agno agent with structured rule-query output.
    """
    return Agent(
        name="clip_query_planner",
        model=model,
        instructions=[CLIP_QUERY_PLANNER_PROMPT],
        output_schema=ClipRuleQueries,
        telemetry=False,
    )
