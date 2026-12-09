from dataclasses import dataclass
import math
import secrets


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    n: int = 1  # outputs per prompt: the other n - 1 are forked once the prompt is computed

    seed: int | None = None
    first_n_token_no_eos: int = 0
    json_schema: dict | str | None = None
    grammar_timeout_s: float = 20.0

    def request_seed(self):
        return secrets.randbits(64) if self.seed is None else self.seed

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError('temperature must be finite and nonnegative')
        if self.seed is not None and not 0 <= self.seed < 2**64:
            raise ValueError('seed must fit in an unsigned 64-bit integer')
        if self.first_n_token_no_eos < 0:
            raise ValueError('first_n_token_no_eos must be nonnegative')
        if not math.isfinite(self.grammar_timeout_s) or self.grammar_timeout_s < 0:
            raise ValueError('grammar_timeout_s must be finite and nonnegative')
        if self.json_schema is not None and (self.ignore_eos or self.first_n_token_no_eos):
            raise ValueError('structured output requires the grammar to control EOS')
        assert self.n >= 1
