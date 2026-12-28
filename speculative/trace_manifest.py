"""Strict, versioned manifests for offline sequential greedy token traces."""
from dataclasses import dataclass
from hashlib import sha256
import json
import re


@dataclass(frozen=True)
class TraceCase:
    id: str
    workload: str
    prompt: tuple[int, ...]
    continuation: tuple[int, ...]
    max_new_tokens: int


@dataclass(frozen=True)
class TraceManifest:
    source_sha256: str
    provenance: str
    target_revision: str
    tokenizer_sha256: str
    runtime: str
    vocab_size: int
    context_limit: int
    eos: int
    cases: tuple[TraceCase, ...]

    def replay_kwargs(self, case: TraceCase) -> dict:
        """Return inputs for replay; the drafter must not see the continuation."""
        if case not in self.cases:
            raise ValueError("Case does not belong to this manifest")
        return dict(prompt=case.prompt, continuation=case.continuation,
                    max_new_tokens=case.max_new_tokens, vocab_size=self.vocab_size,
                    context_limit=self.context_limit, eos=self.eos)


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _keys(obj, expected):
    if type(obj) is not dict or set(obj) != set(expected.split()):
        raise ValueError(f"Expected exactly these fields: {expected}")


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {name}")
    return value


def _string(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"Invalid {name}")
    return value


def load_manifest(raw: bytes) -> TraceManifest:
    """Validate complete traces and fingerprint the exact input bytes.

    Provenance is a declaration, not proof of actual model execution. The
    revision and runtime labels must identify the producer's pinned artifacts
    and settings; the loader cannot verify external artifacts offline.
    """
    if not isinstance(raw, bytes):
        raise TypeError("Manifest input must be bytes")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    _keys(obj, "version provenance target_revision tokenizer_sha256 runtime "
               "vocab_size context_limit eos cases")
    if type(obj["version"]) is not int or obj["version"] != 1:
        raise ValueError("Unsupported manifest version")
    provenance = _string(obj["provenance"], "provenance")
    if provenance not in ("synthetic", "recorded_sequential_greedy"):
        raise ValueError("Unknown trace provenance")
    revision = _string(obj["target_revision"], "target_revision")
    runtime = _string(obj["runtime"], "runtime")
    fingerprint = _string(obj["tokenizer_sha256"], "tokenizer_sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("Expected lowercase SHA-256 tokenizer fingerprint")
    vocab = _integer(obj["vocab_size"], "vocab_size", 1)
    context = _integer(obj["context_limit"], "context_limit", 2)
    eos = _integer(obj["eos"], "eos", 0)
    if eos >= vocab:
        raise ValueError("EOS outside vocabulary")

    def tokens(value):
        if type(value) is not list or any(type(t) is not int or not 0 <= t < vocab
                                         for t in value):
            raise ValueError("Invalid token array")
        return tuple(value)

    if type(obj["cases"]) is not list or not obj["cases"]:
        raise ValueError("At least one trace case is required")
    cases = []
    seen = set()
    for item in obj["cases"]:
        _keys(item, "id workload prompt continuation max_new_tokens")
        case_id = _string(item["id"], "case id")
        if case_id in seen:
            raise ValueError(f"Duplicate case id: {case_id}")
        seen.add(case_id)
        workload = _string(item["workload"], "workload")
        if workload not in ("code", "math", "prose"):
            raise ValueError("Unknown workload")
        prompt, truth = tokens(item["prompt"]), tokens(item["continuation"])
        limit = _integer(item["max_new_tokens"], "max_new_tokens", 0)
        budget = min(limit, context - len(prompt))
        if (not prompt or budget < 0 or len(truth) > budget or eos in truth[:-1]
                or (len(truth) < budget and (not truth or truth[-1] != eos))):
            raise ValueError(f"Invalid or incomplete trace: {case_id}")
        cases.append(TraceCase(case_id, workload, prompt, truth, limit))
    return TraceManifest(sha256(raw).hexdigest(), provenance, revision,
                         fingerprint, runtime, vocab, context, eos, tuple(cases))
