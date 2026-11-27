# Reversible trace-string encoding

`trace_factoring.encode` produces a JSON packet with a deterministic string
dictionary. Repeated whole values and repeated text fragments are stored once;
references retain their positions in the original value tree. Dictionary keys
and scalar types remain unchanged. The reference key is chosen to avoid every
original object key. Decoding reconstructs every original string character,
including whitespace, escaped newlines and code punctuation.

```python
import json

from evaluation.trace_factoring import canonical, decode, encode

trace = json.loads(source_text)
packet = encode(trace)
assert canonical(decode(json.loads(canonical(packet)))) == canonical(trace)
```

The input domain is JSON values with string object keys and finite numbers.
Value equality does not preserve the outer file's indentation, key order,
duplicate textual object keys or numeric spelling. `canonical` rejects
non-finite numbers. The decoder rejects malformed references, including
negative indices and boolean values used as indices.

The packet has five fields: `encoding`, `reference_key`, `fragments`,
`strings`, and `trace`. An object containing only the reserved key represents
text. An integer selects a `strings` entry; a list supplies text parts
directly. In a parts list, literal strings concatenate with integer-indexed
`fragments`. Fragment entries are literal strings, so reference expansion
has two levels and cannot contain reference cycles.

This changes the representation supplied to an evaluator. Exact software
round trips establish preservation of JSON values, not unchanged model
behavior. Context admission and semantic judgment accuracy require separate
measurement. The encoding makes no claim about semantic equivalence between
raw and factored model inputs.
