from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import SelectedFrame, jpeg_data_url

CLIP_OBSERVER_ROLE = "NFL replay assistant"
CLIP_OBSERVER_DESCRIPTION = (
    "Describe what visibly happens in the NFL play and its environment from the frames."
)
CLIP_OBSERVER_INSTRUCTIONS = (
    "You are observing an NFL football play for downstream rule review. Report only what is "
    "visible in the play frames; ignore broadcast graphics, score, clock, down/distance "
    "overlays, logos, signage, crowd, commentary, sideline personnel, equipment, and camera "
    "cuts unless they affect the play. Spend detail on facts that determine rule elements: "
    "contact type and timing and its effect on the player, ball position relative to the "
    "boundary and players, possession and control, and what is not visible. "
    "Give participants' team and name only when clearly identifiable (uniform, markings, "
    "nameplate); otherwise use team colors and jersey number or role. Never guess names.\n\n"
    "Write one clear, chronological account of the whole clip using frame timestamps. Do not "
    "narrate repetitive frames, invent events between frames, or guess when occlusion, blur, "
    "or camera angle limits visibility. If multiple angles or separate plays/cuts appear, "
    "give one consistent account from the clearest view and identify each segment. If another "
    "angle adds no new visible fact, say so in one sentence.\n\n"
    "Report each relevant visible detail precisely, in order, and omit anything not visible:\n"
    "- Field and context: offense/defense, line of scrimmage, yard lines, goal line, end "
    "zone, sidelines, pylons, and first-down marker.\n"
    "- Pre-snap: formation, alignment, motion, shift, snap, and relevant pre-snap contact.\n"
    "- Participants: team, name if known, number, role, orientation, movement, body position, "
    "and location relative to the ball, opponents, and boundary lines.\n"
    "- Ball and play: snap, handoff, pass, catch attempt, kick, punt, or return; ball "
    "direction and trajectory; who has control or possession and when it is held, caught, "
    "bobbled, dropped, knocked loose, fumbled, recovered, or out of view.\n"
    "- Contact: who initiates, who is contacted, body parts and angles, and timing relative "
    "to snap, pass, catch, or boundary. Include blocking, pushing, tackling, "
    "high/low hits, head/neck/helmet/facemask contact, forcible vs incidental contact, "
    "grabbing, wrapping, or restricting movement, defenseless posture, and whether players "
    "play the ball or the opponent. Note any effect on balance, path, reach, catch, throw, "
    "or movement.\n"
    "- Catch and down: firm control and possession, ball touching the ground, feet or body in "
    "bounds, control through the ground, becoming a runner, body part down, and whether the "
    "ball is live, loose, dead, or out of bounds.\n"
    "- Fumble and turnover: when possession is lost, whether the player was down or contacted "
    "first, loose ball direction, recovery, and final possession.\n"
    "- Spot and outcome: forward progress at contact/out of bounds, line to gain, goal line "
    "or pylon, end-zone possession, touchback, safety, scoring, incomplete pass, turnover, "
    "and final visible result. For special teams, include kick type, fair catch signal, "
    "snap/hold, and returner's actions.\n\n"
    "If something is partly visible, describe the visible part and say exactly what remains "
    "obscured; if a detail needed for a penalty, catch, touchdown, fumble, or first-down "
    "ruling is not visible, say so explicitly rather than omitting it. Do not use vague "
    "labels like contested catch; report visible facts. Do not discuss rules, penalties, "
    "flags, officiating, or judgments."
)
CLIP_OBSERVER_QUESTION = "Describe the NFL play and its environment in chronological detail."


def build_clip_observer_message(frames: list[SelectedFrame]) -> Message:
    """Build a user message with timestamped frame images.

    Args:
        frames: Selected frames in chronological order.

    Returns:
        Agno user message containing timestamp labels and image parts.

    Raises:
        ValueError: If no frames are provided.
    """
    if not frames:
        raise ValueError("No frames supplied")
    content: list[dict[str, object]] = []
    for frame in frames:
        content.append({"type": "text", "text": f"[{frame.timestamp:.2f}s]"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": jpeg_data_url(frame.jpeg)},
            }
        )
    content.append({"type": "text", "text": CLIP_OBSERVER_QUESTION})
    return Message(role="user", content=content)


def build_clip_observer_agent(model: OpenAIChat) -> Agent:
    """Build the Agno clip observer agent.

    Args:
        model: Agno chat model used for observation.

    Returns:
        Configured Agno agent with structured clip-facts output.
    """
    return Agent(
        name="clip_observer",
        model=model,
        role=CLIP_OBSERVER_ROLE,
        description=CLIP_OBSERVER_DESCRIPTION,
        instructions=[CLIP_OBSERVER_INSTRUCTIONS],
        expected_output=(
            "One clear chronological account of what visibly happens across all supplied "
            "NFL play frames."
        ),
        output_schema=ClipFacts,
        telemetry=False,
    )
