"""Exercise a supported agent backend (codex / claude_code) against a provider with inert text/image tools.

This makes real provider calls, starts loopback servers, and writes a fresh run
directory. It does not connect to a robot or simulator. Run after installing the
candidate wheel; credentials come from PI_RUA_API_KEY.
"""
import argparse
import gzip
import io
import json
import os
import secrets
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from pi_rua.runtime.agents import create_agent
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.context.prompt import Prompt
from pi_rua.runtime.events import EventBus
from pi_rua.runtime.execution import SerialToolExecutor
from pi_rua.runtime.provider.gateway import ProviderGateway
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolDef, Toolkit, ToolOutput


def fixture_tools():
    """Distinct model call IDs must preserve two intentionally identical calls."""
    calls = []
    nonce = secrets.token_hex(4)
    color = secrets.choice(['red', 'green', 'blue'])
    image = io.BytesIO()
    Image.new('RGB', (128, 128), color).save(image, format='PNG')

    def observe():
        calls.append(('observe', {}))
        return ToolOutput(extra={'nonce': nonce}, images=[ImageAttachment(image.getvalue())])

    def record(nonce):
        calls.append(('record', {'nonce': nonce}))
        return ToolOutput(extra={'recorded': True})

    def finish(color):
        calls.append(('finish', {'color': color}))
        passed = calls == [('observe', {}), ('record', {'nonce': nonce}),
                          ('record', {'nonce': nonce}), ('finish', {'color': expected_color})]
        return ToolOutput(success=passed, error=None if passed else 'Fixture order, nonce or image color mismatch',
                          extra={'submitted': passed})

    expected_color = color
    toolkit = Toolkit()
    definitions = [
        ('observe', 'Return a nonce and an image of one solid color.', observe, {}),
        ('record', 'Record the nonce. Two identical calls are required by the fixture.', record,
         {'nonce': {'type': 'string'}}),
        ('finish', 'Submit the color seen in the observation image.', finish,
         {'color': {'type': 'string', 'enum': ['red', 'green', 'blue']}}),
    ]
    toolkit.register_tools([ToolDef(name=name, spec={'name': name, 'description': description,
        'input_schema': {'type': 'object', 'properties': properties,
                         'required': list(properties), 'additionalProperties': False}},
        handler=handler, readonly=True, provider_id='validation')
        for name, description, handler, properties in definitions])
    return toolkit, calls


def has_image(value):
    if isinstance(value, dict):
        return value.get('type') in {'image_url', 'input_image', 'image'} or any(has_image(v) for v in value.values())
    if isinstance(value, list):
        return any(has_image(v) for v in value)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', choices=['codex', 'claude_code'], required=True)
    parser.add_argument('--model', required=True, help='Model with function calling and image input')
    parser.add_argument('--provider-profile', help='Optional provider profile override')
    parser.add_argument('--provider-url', default=os.environ.get('PI_RUA_PROVIDER_URL'))
    parser.add_argument('--output', type=Path, required=True, help='New artifact directory')
    parser.add_argument('--timeout', type=int, default=180)
    args = parser.parse_args()
    if not args.provider_url:
        parser.error('--provider-url or PI_RUA_PROVIDER_URL is required')
    args.output.mkdir(parents=True, exist_ok=False)
    toolkit, calls = fixture_tools()
    bus = EventBus()
    toolkit.set_event_bus(bus)
    executor = SerialToolExecutor(toolkit)
    executor.bind_event_bus(bus)
    agent = create_agent(args.agent, model=args.model, timeout_s=args.timeout,
        api_key=os.environ.get('PI_RUA_API_KEY'))
    profile = args.provider_profile or f'passthrough.{agent.model_protocol}'
    runtime = agent.model_runtime(profile, bus)
    trace_dir = args.output / runtime.trace_directory
    artifacts = ArtifactStore(args.output)
    gateway = ProviderGateway(args.provider_url, trace_dir=trace_dir, artifacts=artifacts, adapter=runtime.adapter,
        protocol=runtime.protocol, model_binding=runtime.binding, event_bus=bus,
        request_timeout_s=min(args.timeout, 60), max_retries=1, retry_backoff_initial_s=1)
    prompt = Prompt(system='You operate only the provided inert validation tools. Follow the requested order. '
        'Do not use shell, file, search or delegation tools. Never invent a tool result.',
        user='Call observe once. Read its nonce and inspect its image. Call record twice with exactly '
        'the same observed nonce. Finally call finish with the solid image color. Stop after a successful finish.')
    result, errors = None, []
    try:
        endpoint = gateway.start()
        result = agent.run(prompt=prompt, task=prompt.user, toolkit=toolkit, executor=executor,
            max_turns=8, event_bus=bus, session_dir=args.output, model_endpoint=endpoint)
    except Exception as error:
        errors.append(f'{type(error).__name__}: {error}')
    finally:
        for close in (agent.close, gateway.stop, executor.close, artifacts.close):
            try:
                close()
            except Exception as error:
                errors.append(f'Cleanup: {type(error).__name__}: {error}')
    if result is not None and not errors:
        runtime.finalize_records(gateway, result, args.output, bus)
    image_seen = any(has_image(json.loads(gzip.decompress(path.read_bytes())))
                     for path in trace_dir.glob('exchange_*/request.provider.json.gz'))
    passed = bool(result and result.success and not errors and image_seen and len(calls) == 4
                  and all(r['complete'] for r in gateway.trace_records))
    report = {'passed': passed, 'agent': args.agent, 'model': args.model, 'provider_profile': profile,
        'result': asdict(result) if result else None, 'errors': errors, 'calls': calls,
        'image_reached_provider': image_seen,
        'exchange_count': len(gateway.trace_records), 'hardware_validation': False}
    (args.output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': passed, 'report': str(args.output / 'validation.json')}))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
