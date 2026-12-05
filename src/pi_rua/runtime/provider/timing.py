"""Observe SSE content arrival without retaining generated text in telemetry."""
import json


class ContentTiming:
    def __init__(self, record: dict):
        self.record = record
        self.buffer = b''
        self.lines = []
        self.discard = False

    def feed(self, chunk: bytes, elapsed: float) -> None:
        self.buffer += chunk
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            line = line.rstrip(b'\r')
            if not line:
                self._event(elapsed)
                self.lines = []
                self.discard = False
            elif line.startswith(b'data:') and not self.discard:
                self.lines.append(line[5:].lstrip())
                if sum(map(len, self.lines)) > 1024 * 1024:
                    self.lines = []
                    self.discard = True
        if len(self.buffer) > 1024 * 1024:
            self.buffer = b''
            self.discard = True

    def _merge_usage(self, usage: dict) -> None:
        merged = dict(self.record.get('raw_usage') or {})
        merged.update(usage)
        self.record['raw_usage'] = merged

    def _update_response_metadata(self, data: dict, event: object) -> None:
        response = data.get('response') or {}
        if isinstance(response, dict):
            if isinstance(response.get('usage'), dict):
                self.record['raw_usage'] = response['usage']
            if response.get('id'):
                self.record['provider_response_id'] = response['id']
        # Anthropic Messages SSE: usage is split across message_start and message_delta.
        if event == 'message_start' and isinstance(data.get('message'), dict):
            message = data['message']
            if message.get('id'):
                self.record['provider_response_id'] = message['id']
            if isinstance(message.get('usage'), dict):
                self._merge_usage(message['usage'])
        elif event == 'message_delta' and isinstance(data.get('usage'), dict):
            self._merge_usage(data['usage'])

    def _event(self, elapsed: float) -> None:
        if self.discard or not self.lines:
            return
        try:
            data = json.loads(b'\n'.join(self.lines))
        except (ValueError, UnicodeDecodeError):
            return
        if not isinstance(data, dict):
            return
        self.record['last_event_s'] = elapsed
        event = data.get('type', '')
        self._update_response_metadata(data, event)
        kinds = _extract_content_kinds(data, event)
        if kinds:
            self.record.setdefault('first_content_s', elapsed)
            self.record['last_content_s'] = elapsed
            self.record['content_events'] = self.record.get('content_events', 0) + 1
            for kind in kinds:
                self.record.setdefault(f'first_{kind}_s', elapsed)


def _extract_anthropic_delta_kinds(data: dict, event: object) -> set[str]:
    if event != 'content_block_delta' or not isinstance(data.get('delta'), dict):
        return set()
    delta = data['delta']
    delta_type = delta.get('type', '')
    if delta_type == 'text_delta' and delta.get('text'):
        return {'text'}
    if delta_type == 'thinking_delta' and delta.get('thinking'):
        return {'reasoning'}
    if delta_type == 'input_json_delta' and delta.get('partial_json'):
        return {'tool'}
    return set()


def _extract_responses_delta_kinds(data: dict, event: object) -> set[str]:
    if not (isinstance(event, str) and event.endswith('.delta') and isinstance(data.get('delta'), str) and data['delta']):
        return set()
    if event == 'response.output_text.delta':
        return {'text'}
    if 'reasoning' in event:
        return {'reasoning'}
    if 'function_call_arguments' in event or 'custom_tool_call_input' in event:
        return {'tool'}
    return set()


def _extract_chat_choice_kinds(data: dict) -> set[str]:
    kinds: set[str] = set()
    choices = data.get('choices')
    for choice in choices if isinstance(choices, list) else []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get('delta') or {}
        if not isinstance(delta, dict):
            continue
        if delta.get('content'):
            kinds.add('text')
        if delta.get('reasoning_content'):
            kinds.add('reasoning')
        calls = delta.get('tool_calls')
        for call in calls if isinstance(calls, list) else []:
            function = call.get('function') if isinstance(call, dict) else None
            if isinstance(function, dict) and function.get('arguments'):
                kinds.add('tool')
    return kinds


def _extract_content_kinds(data: dict, event: object) -> set[str]:
    return (
        _extract_anthropic_delta_kinds(data, event)
        | _extract_responses_delta_kinds(data, event)
        | _extract_chat_choice_kinds(data)
    )
