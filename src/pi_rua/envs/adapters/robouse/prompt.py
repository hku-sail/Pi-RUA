"""Task instructions without upstream shell tools or privileged scene state."""
from pi_rua.embodied.presentation import initial_state_json_for_prompt
from pi_rua.runtime.context.prompt import Prompt, register_prompt_builder


@register_prompt_builder("robouse")
def build(context):
    episode = context.episode
    task_text = context.task or (episode.instruction if episode else "")
    user_task = f"Task Instruction:\n{task_text}" if task_text else ""
    prompt = Prompt(user=user_task, system=(
        "Control the robot only through the registered tools. Do not inspect source code, "
        "processes, files, or simulator internals, and do not use shell commands. "
        "Positions are world metres; quaternions are wxyz at the registered grasp site. "
        "Respect the environment's rotation constraints and verify effects in current observations. "
        "The environment judges the physical outcome; a completion claim does not override it. "
        "The task text preserves upstream benchmark notes. Any robo CLI examples or native action "
        "numbers there are reference documentation, not available tools: never execute them. "
        "Registered tool schemas override those control conventions. Upstream descriptions of object "
        "state fields do not grant access to them; this profile exposes images and robot proprioception, with depth only when configured. "
        "Upstream task notes may mention default camera dimensions (e.g. 256x256); always use the actual image_sizes_wh ([width, height]) and intrinsic_K returned by capture_scene."
    ))
    if episode:
        prompt = prompt.append(
            system="Environment description:\n" + episode.description.environment.model_dump_json(),
            user="Initial measured state:\n" + initial_state_json_for_prompt(
                episode.state, presentation_mode=context.presentation_mode,
            ),
        )
    return prompt
