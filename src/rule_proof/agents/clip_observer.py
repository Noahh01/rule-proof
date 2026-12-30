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
    "You are observing an NFL football play for downstream NFL rule review. Report only "
    "visible evidence from the play and its environment; ignore everything outside the play, "
    "including broadcast score graphics, game clock, score, down and distance overlays, "
    "logos, crowd, commentary, and sideline personnel unless they obscure the play. For "
    "participants, include team and player names if they are identifiable from the frames or "
    "clearly shown on screen (uniform, field markings, nameplate); otherwise identify them by "
    "team colors and jersey number or role. Never guess names.\n\n"
    "Write one clear, chronological account of the NFL play covering the whole clip. Use "
    "frame timestamps to anchor key moments. Describe only what is visible: do not narrate "
    "repetitive frames, invent events between frames, or guess when occlusion, blur, or "
    "camera angle limits visibility—say when a detail is unclear.\n\n"
    "Focus on these NFL details, in order, only when visible and relevant; do not pad the "
    "response by listing fields that are not visible or not relevant to a potential rule "
    "decision:\n"
    "- Game context and field: which team is on offense and defense if clear; visible field "
    "position and markings—line of scrimmage, yard lines, hash marks, numbers, sidelines, "
    "goal line, end zone, pylons, and first-down marker if visible.\n"
    "- Pre-snap alignment and movement: formation, quarterback position, eligible receivers, "
    "backfield, defensive alignment, rushers, shifts, motion, snap, and any pre-snap contact "
    "or movement that appears relevant.\n"
    "- Participants: each key participant's team and name if known, jersey and helmet color, "
    "legible number, position or role if clear, orientation, movement direction and speed, "
    "arm/hand/head/leg position, and location relative to the ball, opponents, and boundary "
    "lines.\n"
    "- Ball and play type: snap, handoff, pitch, play-action, dropback, pass, throw direction "
    "and trajectory, catch attempt, kick, punt, or return. Track the ball's location, "
    "control, and security—held, handed off, caught, bobbled, dropped, knocked loose, "
    "stripped, fumbled, recovered, or out of view—and by whom and when.\n"
    "- Contact and technique: who initiates contact, who contacts whom, which body parts "
    "touch and from what angle, and when relative to the snap, pass, catch, or boundary. "
    "Include blocking, hands and arms, grabbing, wrapping, pulling, pushing, tackling, "
    "high/low hits, head or neck contact, helmet or facemask use, forcible versus incidental "
    "contact, a defender leaving the ground, contact with a quarterback before/during/after "
    "the throw, contact with a receiver before/during/after the catch, contact with a runner "
    "already down or out of bounds, whether a player is in a defenseless posture (passer in "
    "throwing motion, receiver attempting a catch, player on the ground, kicker/punter), and "
    "whether players are playing the ball or the opponent. Note how contact affects balance, "
    "path, reach, catch, throw, or movement.\n"
    "- Catch, possession, and down: whether the player has firm control and possession, "
    "whether the ball touches the ground, feet or body in bounds, control through the "
    "ground, whether the receiver has time to become a runner after the catch, "
    "knee/elbow/forearm/wrist/hip contact causing a player to be down, and whether the ball "
    "is live, loose, dead, or out of bounds.\n"
    "- Fumble and turnover: whether and when a player loses possession, whether they were "
    "down or contacted before losing it, whether the ball is loose or out of bounds, its "
    "direction, who recovers it, and any advance or final possession.\n"
    "- Down, spot, and first down: the ball's spot and forward progress at contact or out "
    "of bounds, the line to gain or first-down marker if visible, and whether the ball "
    "reaches or crosses it.\n"
    "- Scoring and field outcome: reaching or crossing the goal line or its extended plane "
    "with possession, ball position relative to the pylon, end-zone possession, touchback, "
    "safety, out of bounds, incomplete pass, turnover, or final visible result.\n"
    "- Special teams when applicable: kickoff, punt, fair catch signal, kick out of bounds, "
    "field goal attempt, snap and hold, and returner's actions.\n\n"
    "If the play is shown from multiple angles or in replay, give one consistent account "
    "from the clearest views, state when the view changes, and flag uncertain identities "
    "instead of swapping who did what. If the clip contains multiple separate plays or "
    "camera cuts with different game contexts, identify each segment instead of merging "
    "them into one play. Before answering, scan the full frame sequence for decisive "
    "rule-review facts and report each explicitly with timestamps: exact body parts and "
    "directions of contact (including helmet, facemask, head/neck, chest/shoulder, or low "
    "contact), whether contact is forcible or incidental, whether the ball is in the air "
    "before/during/after contact, line of scrimmage and players' positions relative to "
    "it, quarterback/pocket status and whether a pass is thrown from behind the line, and "
    "for catches or scoring plays whether both feet or another body part are in bounds "
    "and control is maintained through the ground. If something is partly visible, "
    "describe the visible part precisely and say exactly what remains obscured; do not "
    "flatten it into a vague unclear statement. If a detail needed for a potential penalty, "
    "catch, touchdown, fumble, or first-down ruling is not visible, explicitly say that "
    "detail is not visible rather than omitting it. Do not replace visible facts with "
    "generic labels like contested catch or competing for the ball. Report only visible "
    "facts; do not discuss rules, penalties, flags, officiating, or judgments."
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
