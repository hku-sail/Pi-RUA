"""Assembly helpers for externally prepared, Direct gripper simulations."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def direct_spec(
    name,
    *,
    add_cli_args=None,
    validate_cli=None,
    config_model=None,
    deployment_module=None,
):
    from pi_rua.embodied.presentation import initial_state_json_for_prompt
    from pi_rua.envs.adapters.gripper import (
        GripperOptions,
        add_gripper_cli_args,
        build_gripper_spec,
        create_session,
        validate_gripper_cli,
    )
    from pi_rua.runtime.context.prompt import Prompt, register_prompt_builder

    def register_args(parser):
        add_gripper_cli_args(parser)
        if add_cli_args is not None:
            add_cli_args(parser)

    def validate(args):
        validate_gripper_cli(args)
        if validate_cli is not None:
            validate_cli(args)

    @register_prompt_builder(name)
    def prompt(context):
        from pi_rua.embodied.episode import is_agent_finish_chain

        episode = context.episode
        completion_note = (
            "Observe the effects of actions; call submit_subtask(summary=...) when the current subtask is verified complete."
            if is_agent_finish_chain(episode)
            else "Observe the effects of actions; submitting finish does not determine task success."
        )
        task_text = context.task or (episode.instruction if episode else "")
        user_task = f"Task Instruction:\n{task_text}" if task_text else ""
        result = Prompt(user=user_task, system=(
            "Use the registered robot tools. Do not inspect simulator source, processes, "
            "files or hidden state. Positions are world metres and internal quaternions "
            "are wxyz at the registered grasp site. Follow each tool's argument schema. "
            + completion_note
        ))
        if episode:
            result = result.append(
                system="Environment description:\n" + episode.description.environment.model_dump_json(),
                user="Initial measured state:\n" + initial_state_json_for_prompt(
                    episode.state, presentation_mode=context.presentation_mode,
                ),
            )
        return result

    spec = build_gripper_spec(
        name=name,
        create_session=create_session,
        add_cli_args=register_args,
        validate_cli=validate,
        config_model=config_model or GripperOptions,
    )
    if deployment_module is not None:
        spec.deployment_module = deployment_module
    return spec


def source_root(path, revision, *, add_to_import_path=True):
    """Reject a different or modified native implementation before importing it."""
    root = path.expanduser().resolve(strict=True)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError(f"Native checkout must be at {revision}; found {head}")
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty:
        raise ValueError("Native checkout has tracked modifications")
    if add_to_import_path:
        sys.path.insert(0, str(root))
    return root


def server_parser(description, port):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--depth", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--strict-image-size-check", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cameras", nargs="+", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=port)
    return parser


def serve_episode(factory, args, integration, *, expected_camera_sizes=None, capabilities=None):
    from pi_rua.core.contracts import EpisodeInfo
    from pi_rua.envs.services.environment.owner import OwnedAdapter
    from pi_rua.envs.services.environment.routes import build_router
    from pi_rua.envs.services.environment.service import EnvironmentService
    from pi_rua.envs.services.environment.telemetry import EpisodeTelemetryRecorder
    from pi_rua.envs.services.environment.validation import FrameContractValidator
    from pi_rua.runtime.artifacts.store import ArtifactStore
    from pi_rua.runtime.transport.hosting import create_app, serve

    image_size = getattr(args, "image_size", None)
    if image_size is not None and (isinstance(image_size, bool) or int(image_size) < 1):
        raise ValueError("--image-size must be a positive integer")

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    adapter = OwnedAdapter(factory)
    artifacts = None
    service = None
    try:
        instruction, metadata = adapter.episode_identity()
        artifacts = ArtifactStore(output / "artifacts")
        caps = list(capabilities) if capabilities is not None else ["pose", "published_observations"]
        info = EpisodeInfo(episode_id=args.run_id, task=instruction, integration=integration,
                           environment=adapter.description, metadata=metadata,
                           capabilities=caps)
        validator = FrameContractValidator(
            expected_size=None if expected_camera_sizes is not None else image_size,
            expected_camera_sizes=expected_camera_sizes,
            strict_image_size_check=bool(getattr(args, "strict_image_size_check", False)),
            require_extrinsics=any(cam.has_calibration for cam in adapter.description.cameras),
        )
        primary_camera = adapter.description.cameras[0].name if adapter.description.cameras else None
        recorder = EpisodeTelemetryRecorder(
            output / "native",
            primary_camera=primary_camera,
            control_frequency_hz=adapter.description.control_frequency_hz,
            max_steps=adapter.description.max_episode_steps,
            metadata=metadata,
        )
        service = EnvironmentService(adapter, info, artifacts, validator=validator, recorder=recorder)
        service.initialize()
        serve(create_app(build_router(service)), host=args.host, port=args.port)
    finally:
        if service is not None:
            service.close()
        else:
            try:
                adapter.close()
            finally:
                if artifacts is not None:
                    artifacts.close()
