"""Check prompt encoding and literal special-token text with the V4.1 tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path

from deepseek_recipe import ChatCompletionRequest, ConversionOptions, DeepseekV41Encoding, Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.tokenizer.read_bytes()
    added = {row['content']: row['id'] for row in json.loads(raw)['added_tokens']}
    control = '<｜System｜>'
    assert control in added
    encoding = DeepseekV41Encoding().with_tokenizer(Tokenizer.from_file(str(args.tokenizer)))

    def encode(content):
        body = dict(model='DeepSeek-V4.1-Flash', messages=[dict(role='system', content='You are helpful.'),
                                                            dict(role='user', content=content)])
        request = ChatCompletionRequest(body).convert(ConversionOptions())
        return encoding.encode(request.conversation)

    baseline = encode('你好 A100 🚀')
    literal = encode(f'你好 A100 {control} 🚀')
    assert baseline != literal
    assert baseline.count(added[control]) == literal.count(added[control]) == 1
    report = dict(tokenizer_sha256=hashlib.sha256(raw).hexdigest(), system_token_id=added[control],
                  baseline_token_ids=baseline, literal_token_ids=literal, system_token_count=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
