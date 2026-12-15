"""Protocol boundary tests; live model and simulator validation are separate."""
import copy
import json
import os
import unittest
from pathlib import Path

from pi_rua.runtime.provider.backends.sglang.chat_completions import _image_count
from pi_rua.runtime.provider.preflight import load_recorded_request
from pi_rua.runtime.provider.protocols.sse import decode_events, encode_events
from pi_rua.runtime.provider.registry import build_provider_adapter


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.adapter = build_provider_adapter('sglang.chat_completions', client_protocol='responses')
        self.request = {
            'model': 'Qwen/Qwen3.8-Flash-Next', 'stream': False,
            'tools': [{'type': 'namespace', 'name': ns, 'tools': [
                {'type': 'function', 'name': 'observe', 'parameters': {'type': 'object', 'properties': {'camera': {'type': 'string'}}}}
            ]} for ns in ['left', 'right']],
            'input': [
                {'role': 'user', 'content': [{'type': 'input_text', 'text': 'Observe both.'}, {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'}]},
                {'type': 'reasoning', 'summary': [{'type': 'summary_text', 'text': 'Use both cameras.'}]},
                {'type': 'message', 'role': 'assistant', 'phase': 'commentary', 'content': [{'type': 'output_text', 'text': 'Observing.'}]},
                *[{'type': 'function_call', 'namespace': ns, 'name': 'observe', 'call_id': ns, 'arguments': '{"camera":"front"}'} for ns in ['left', 'right']],
                *[{'type': 'function_call_output', 'call_id': ns, 'output': ns + ' result'} for ns in ['left', 'right']],
            ],
        }

    def reply(self, reason='tool_calls', arguments='{"camera":"wrist"}'):
        return {'id': 'chat1', 'model': self.request['model'], 'created': 1,
                'choices': [{'finish_reason': reason, 'message': {'reasoning_content': 'Next view.', 'content': None,
                'tool_calls': [{'id': 'next', 'type': 'function', 'function': {'name': 'left__observe', 'arguments': arguments}}]}}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120, 'prompt_tokens_details': {'cached_tokens': 80}}}

    def test_history_images_and_immutability(self):
        original = copy.deepcopy(self.request)
        result = self.adapter.encode_request(self.request).body
        self.assertEqual(self.request, original)
        assistant = [m for m in result['messages'] if m['role'] == 'assistant']
        self.assertEqual(len(assistant), 1)
        self.assertEqual(assistant[0]['reasoning_content'], 'Use both cameras.')
        self.assertEqual(assistant[0]['content'], 'Observing.')
        self.assertEqual(len(assistant[0]['tool_calls']), 2)
        self.assertNotIn('phase', assistant[0])
        self.assertEqual(result['messages'][0]['content'][1]['image_url']['url'], 'data:image/png;base64,AAAA')
        self.assertEqual([t['function']['name'] for t in result['tools']], ['left__observe', 'right__observe'])
        self.assertEqual([m['tool_call_id'] for m in result['messages'] if m['role'] == 'tool'], ['left', 'right'])

    def test_defaults_and_explicit_overrides(self):
        body = self.adapter.encode_request(self.request).body
        self.assertEqual((body['reasoning_effort'], body['max_tokens'], body['temperature'], body['top_p'], body['top_k']), ('xhigh', 65536, 1.0, .95, 20))
        self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': True, 'preserve_thinking': True})
        request = dict(self.request, max_output_tokens=4096, reasoning={'effort': 'medium'}, temperature=0, top_p=.8, top_k=10, stream=True,
                       chat_template_kwargs={'preserve_thinking': False}, stream_options={'continuous_usage_stats': True})
        original = copy.deepcopy(request)
        body = self.adapter.encode_request(request).body
        self.assertEqual(request, original)
        self.assertEqual((body['max_tokens'], body['temperature'], body['top_p'], body['top_k'], body['reasoning_effort']), (4096, 0, .8, 10, 'medium'))
        self.assertEqual(body['stream_options'], {'include_usage': True, 'continuous_usage_stats': True})
        self.assertFalse(body['chat_template_kwargs']['preserve_thinking'])
        self.assertNotIn('thinking', body)
        self.assertNotIn('enable_thinking', body)
        with self.assertRaises(ValueError):
            self.adapter.encode_request(dict(request, max_tokens=100))
        with self.assertRaisesRegex(ValueError, 'supports reasoning'):
            self.adapter.encode_request(dict(self.request, reasoning={'effort': 'high'}))

    def test_json_restores_names_and_multiturn_reasoning(self):
        encoded = self.adapter.encode_request(self.request)
        reply = self.reply()
        reply['usage']['reasoning_tokens'] = 9
        result = json.loads(self.adapter.decode_response(json.dumps(reply).encode(), encoded.decode_state).body)
        call = result['output'][-1]
        self.assertEqual((call['namespace'], call['name'], call['call_id']), ('left', 'observe', 'next'))
        self.assertEqual(result['usage']['input_tokens_details']['cached_tokens'], 80)
        self.assertEqual(result['usage']['output_tokens_details']['reasoning_tokens'], 9)
        follow = copy.deepcopy(self.request)
        follow['input'] += result['output'] + [{'type': 'function_call_output', 'call_id': 'next', 'output': 'visible'}]
        body = self.adapter.encode_request(follow).body
        self.assertEqual(body['messages'][-2]['reasoning_content'], 'Next view.')
        self.assertEqual(body['messages'][-1]['tool_call_id'], 'next')

    def test_stream_parallel_fragmented_calls(self):
        request = dict(self.request, stream=True)
        state = self.adapter.encode_request(request).decode_state
        chunks = [
            {'id': 'stream1', 'choices': [{'delta': {'reasoning_content': 'Use tools.'}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'a', 'function': {'name': 'left__observe', 'arguments': '{'}}, {'index': 1, 'id': 'b', 'function': {'name': 'right__observe', 'arguments': '{}'}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '}'}}]}, 'finish_reason': 'tool_calls'}]},
            {'choices': [], 'usage': {'prompt_tokens': 12, 'completion_tokens': 8, 'total_tokens': 20}},
        ]
        result = self.adapter.decode_response(encode_events(chunks, has_done=True), state)
        events, done = decode_events(result.body)
        self.assertTrue(done)
        response = next(e['response'] for e in events if e['type'] == 'response.completed')
        self.assertEqual([(x['namespace'], x['call_id']) for x in response['output'] if x['type'] == 'function_call'], [('left', 'a'), ('right', 'b')])
        self.assertEqual(response['usage']['total_tokens'], 20)

    def test_rejects_incomplete_or_invalid_calls(self):
        state = self.adapter.encode_request(self.request).decode_state
        for reason, args in [('length', '{}'), ('tool_calls', '{'), ('tool_calls', '[]'), (None, '{}')]:
            with self.subTest(reason=reason, arguments=args), self.assertRaises(ValueError):
                self.adapter.decode_response(json.dumps(self.reply(reason, args)).encode(), state)
        reply = self.reply('length')
        reply['choices'][0]['message'] = {'content': 'partial'}
        body = json.loads(self.adapter.decode_response(json.dumps(reply).encode(), state).body)
        self.assertEqual(body['status'], 'incomplete')
        self.assertEqual(body['incomplete_details'], {'reason': 'max_output_tokens'})

    def test_rl_max_tokens_treats_length_as_completed(self):
        prev = os.environ.get('PI_RUA_RL_MAX_TOKENS_PER_TURN')
        os.environ['PI_RUA_RL_MAX_TOKENS_PER_TURN'] = '8192'
        try:
            encoded = self.adapter.encode_request(self.request)
            self.assertEqual(encoded.body['max_tokens'], 8192)
            # Truncated tool calls are still rejected even in RL mode.
            with self.assertRaises(ValueError):
                self.adapter.decode_response(json.dumps(self.reply('length', '{}')).encode(), encoded.decode_state)
            # Reasoning/text hitting the RL per-turn cap completes cleanly so Codex hands
            # control back for a user nudge instead of auto-continuing and forking chains.
            reply = self.reply('length')
            reply['choices'][0]['message'] = {'reasoning_content': 'long think...', 'content': ''}
            body = json.loads(self.adapter.decode_response(json.dumps(reply).encode(), encoded.decode_state).body)
            self.assertEqual(body['status'], 'completed')
            self.assertNotIn('incomplete_details', body)
        finally:
            if prev is None:
                os.environ.pop('PI_RUA_RL_MAX_TOKENS_PER_TURN', None)
            else:
                os.environ['PI_RUA_RL_MAX_TOKENS_PER_TURN'] = prev

    def test_opaque_reasoning_is_not_silently_lost(self):
        request = dict(self.request, input=[{'type': 'reasoning', 'summary': [], 'encrypted_content': 'unknown'}])
        with self.assertRaisesRegex(ValueError, 'opaque-only'):
            self.adapter.encode_request(request)
        request['input'][0]['content'] = [{'type': 'reasoning_text', 'text': 'Readable'}]
        request['input'][0]['summary'] = [{'type': 'summary_text', 'text': ''}]
        self.assertEqual(self.adapter.encode_request(request).body['messages'][0]['reasoning_content'], 'Readable')

    def test_tool_choice_and_url(self):
        request = dict(self.request, tool_choice={'type': 'function', 'namespace': 'right', 'name': 'observe'})
        self.assertEqual(self.adapter.encode_request(request).body['tool_choice']['function']['name'], 'right__observe')
        self.assertEqual(self.adapter.target_url('http://localhost:8000/v1', '/v1/responses'), 'http://localhost:8000/v1/chat/completions')
        # Compaction / tool-free requests must not forward generic tool_choice when tools=[]
        for generic in ('auto', 'none'):
            no_tools = dict(self.request, tools=[], tool_choice=generic)
            self.assertNotIn('tool_choice', self.adapter.encode_request(no_tools).body)

    def test_qwen_single_system_message(self):
        request = dict(self.request, instructions='Primary', input=[{'role': 'developer', 'content': 'Additional'}] + self.request['input'])
        body = self.adapter.encode_request(request).body
        self.assertEqual(body['messages'][0], {'role': 'system', 'content': 'Primary\n\nAdditional'})
        self.assertEqual(sum(m['role'] == 'system' for m in body['messages']), 1)
        request['input'] += [{'role': 'developer', 'content': 'Late instruction'}]
        with self.assertRaisesRegex(ValueError, 'interleaved system'):
            self.adapter.encode_request(request)

    def test_unhydrated_images_fail_explicitly(self):
        for ref_key in ('$uni_robot_agent_image', '$pi_rua_image'):
            history = [{'role': 'user', 'content': [{'type': 'input_image', 'image_url': {ref_key: 'images/example.png'}}]}]
            request = dict(self.request, input=history)
            with self.subTest(ref_key=ref_key, target='_image_count'), self.assertRaisesRegex(ValueError, 'hydrated'):
                _image_count(history, {'input_image', 'output_image', 'image'})
            with self.subTest(ref_key=ref_key, target='encode_request'), self.assertRaisesRegex(ValueError, 'hydrated'):
                self.adapter.encode_request(request)

    @unittest.skipUnless(os.environ.get('MODEL_ADAPTER_REAL_REQUEST'), 'Set recorded request fixture path')
    def test_recorded_failure_history(self):
        request = load_recorded_request(Path(os.environ['MODEL_ADAPTER_REAL_REQUEST']))
        original = copy.deepcopy(request)
        body = self.adapter.encode_request(request).body
        self.assertEqual(request, original)
        self.assertGreater(sum(x.get('type') == 'reasoning' for x in request['input']), 0)
        for message in body['messages']:
            if message['role'] == 'assistant':
                self.assertTrue(message.get('tool_calls') or message.get('content', '').strip())
                self.assertNotIn('phase', message)


if __name__ == '__main__':
    unittest.main()
