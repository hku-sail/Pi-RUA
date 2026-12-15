"""Robot facts and dynamic environment; operational policy lives in protocol assets."""

from pi_rua.embodied.presentation import initial_state_json_for_prompt
from pi_rua.runtime.context.prompt import Prompt, register_prompt_builder


@register_prompt_builder("i2rt")
def build(context):
    episode = context.episode
    metadata = episode.description.environment.metadata if episode else {}
    profile = metadata.get("camera_profile", dict(width=848, height=480))
    live = metadata.get("motion_enabled", False)
    prompt = Prompt(
        user=context.task or (episode.instruction if episode else ""),
        system=(
            "Robot: i2rt YAM Ultra v1 dual arms with linear_4310 grippers. "
            "World origin is the midpoint of parallel arm bases, left base on +y; z=0 is not the tabletop. "
            "Positions use metres, joints/angles radians. plan_motion Pose uses position plus wxyz quaternion; "
            "move uses its declared position/rotate or fixed-axis XYZ RPY schema. "
            f"Control frame: {metadata.get('control_frame', 'see Environment')}. "
            f"Images: rectified {profile['width']}x{profile['height']} RGB. "
            "Camera calibration use status is supplied in Environment. "
            "Locate pixels are [row,col]. Hardware camera exposure synchronization is not established. "
            + (
                "The controller supplies fresh measured joint/gripper feedback. "
                "Gripper is normalized: 0 closed, 1 open; retained command differs from measured opening after contact. "
                "Each accepted control command initiates bounded trajectory execution; tool steps are not servo ticks. "
                "Arrival, stopping or failure is determined by the returned result and measured feedback. "
                "Gripper endpoint operations run after each underlying arm target arrives, not concurrently. "
                "This integration rejects combined displacement and changed gripper commands; use separate operations. "
                "Controller mode and limits are supplied by Environment and state. "
                "finish requests stop-to-hold; controller shutdown removes torque. "
                if live
                else "Execution is disabled. Recorded captures retain their historical timestamp; no continuous live telemetry. "
                "Gripper values are unavailable placeholders. Preview timing is nominal. "
            )
            + "finish accepts summary only; physical outcome is unscored by the service. "
            "Collision checking is unavailable; read the published capability flags."
        ),
    )
    if episode:
        prompt = prompt.append(
            system="Environment:\n" + episode.description.environment.model_dump_json(),
            user="Snapshot state:\n"
            + initial_state_json_for_prompt(episode.state, presentation_mode=context.presentation_mode),
        )
    return prompt
