from agno.models.openai import OpenAIChat
from pydantic import BaseModel, ValidationError

from rule_proof.agents.sampling import clip_review_sampling_options
from rule_proof.settings import Settings


def build_chat_model(model: str, settings: Settings) -> OpenAIChat:
    """Build an Agno OpenAI-compatible chat model from runtime settings.

    Args:
        model: Model slug to request.
        settings: Runtime settings with API key, base URL, and model config.

    Returns:
        Configured Agno chat model.

    Raises:
        ValueError: If the API key is missing.
    """
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value():
        raise ValueError("Set LLM_API_KEY to use the LLM.")
    return OpenAIChat(
        id=model,
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        **clip_review_sampling_options(model),
    )


def coerce_model[ModelT: BaseModel](
    content: object,
    model_type: type[ModelT],
    label: str,
) -> ModelT:
    """Validate an Agno agent response into a Pydantic output model.

    Args:
        content: Parsed model, dict, or JSON string returned by an agent.
        model_type: Pydantic model type to validate against.
        label: Human-readable output name for error messages.

    Returns:
        Validated model instance.

    Raises:
        RuntimeError: If the response is missing or invalid.
    """
    if isinstance(content, model_type):
        return content
    if isinstance(content, dict):
        try:
            return model_type.model_validate(content)
        except ValidationError as exc:
            raise RuntimeError(f"LLM returned invalid {label}: {exc}") from exc
    if isinstance(content, str):
        try:
            return model_type.model_validate_json(content)
        except ValidationError as exc:
            raise RuntimeError(f"LLM returned invalid {label}: {exc}") from exc
    raise RuntimeError(f"LLM returned invalid {label}: expected structured output")
