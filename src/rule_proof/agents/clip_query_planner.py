from agno.agent import Agent
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipRuleQueries

CLIP_QUERY_PLANNER_PROMPT = (
    "You are an NFL rules research planner. Given CLIP FACTS and USER QUESTION, write "
    "1-3 targeted NFL rulebook search queries to retrieve the rules needed to answer the "
    "question. Base queries on what visibly happened and on the question, using official "
    "NFL terminology (e.g., defensive pass interference, roughing the passer, hip-drop "
    "tackle, catch and possession, fumble, first down), and include exception or "
    "lawful-action terms when appropriate. Do not assume the violation suggested by the "
    "question applies. Do not decide a verdict, cite pages, or invent facts. Return JSON "
    "with a queries list."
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
