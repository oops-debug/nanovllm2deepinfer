"""Replay the same backend stream through the three DeepSeek Recipe protocol adapters."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from deepseek_recipe import (ChatCompletionRequest, ConversionOptions, InferenceChunk,
                             InferenceFinishReason, MessagesRequest, ResponsesRequest, StreamProcessor)

MODEL = 'DeepSeek-V4.1-Flash'
TEXT = '你好，A100 🚀'


def content(protocol, events):
    if protocol == 'chat':
        return ''.join((choice.get('delta', {}).get('content') or '')
                       for event in events for choice in event['choices'])
    if protocol == 'responses':
        return ''.join(event['delta'] for event in events if event['type'] == 'response.output_text.delta')
    return ''.join(event['delta']['text'] for event in events if event['type'] == 'content_block_delta'
                   and event['delta']['type'] == 'text_delta')


def replay(protocol, request_type, body, chunks, reason):
    request = request_type(dict(model=MODEL, stream=True, **body)).convert(ConversionOptions(default_thinking_mode=False))
    options = request.parsing_options
    assert request.resolve_max_tokens(10, 64) == 16
    generator = request_type.chunk_generator(request, 'id-a100-replay', MODEL)
    processor = StreamProcessor(generator, options)
    try:
        events = list(processor.push(InferenceChunk.ready()))
        for chunk in chunks:
            events.extend(processor.push(InferenceChunk.text(chunk, token_count=1)))
        events.extend(processor.push(InferenceChunk.finish(reason)))
        events.extend(processor.finish())
        decoded = [json.loads(event.to_json()) for event in events]
        assert content(protocol, decoded) == TEXT, (protocol, content(protocol, decoded), decoded)
        if protocol == 'chat':
            stop = [choice['finish_reason'] for event in decoded for choice in event['choices'] if choice.get('finish_reason')]
            assert stop == ['length' if reason == InferenceFinishReason.Length else 'stop']
        else:
            terminals = [event['type'] for event in decoded]
            if protocol == 'responses':
                assert ('response.incomplete' if reason == InferenceFinishReason.Length else 'response.completed') in terminals
            else:
                stop = [event['delta']['stop_reason'] for event in decoded if event['type'] == 'message_delta'
                        and event['delta'].get('stop_reason')]
                assert stop == ['max_tokens' if reason == InferenceFinishReason.Length else 'end_turn']
                assert terminals[-1] == 'message_stop'
        return decoded
    finally:
        processor.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    message = [dict(role='user', content='Hello')]
    protocols = {
        'chat': (ChatCompletionRequest, dict(messages=message, max_tokens=16, thinking={'type': 'disabled'})),
        'responses': (ResponsesRequest, dict(input='Hello', max_output_tokens=16)),
        'messages': (MessagesRequest, dict(messages=message, max_tokens=16, thinking={'type': 'disabled'})),
    }
    traces = {}
    cases = [('one_chunk', [TEXT], InferenceFinishReason.Stop),
             ('split', list(TEXT), InferenceFinishReason.Stop),
             ('length', list(TEXT), InferenceFinishReason.Length)]
    for protocol, (cls, body) in protocols.items():
        traces[protocol] = {name: replay(protocol, cls, body, chunks, reason) for name, chunks, reason in cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(recipe=version('deepseek-recipe'), cases=traces),
                                      indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
