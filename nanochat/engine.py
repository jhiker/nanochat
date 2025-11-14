"""
Engine for efficient inference of our models.

Everything works around token sequences:
- The user can send token sequences to the engine
- The engine returns the next token

Notes:
- The engine knows nothing about tokenization, it's purely token id sequences.

The whole thing is made as efficient as possible.
"""

import torch
import torch.nn.functional as F
import signal
import warnings
from contextlib import contextmanager
from collections import deque
from nanochat.common import compute_init
from nanochat.checkpoint_manager import load_model
import json

# -----------------------------------------------------------------------------
# Calculator tool helpers
@contextmanager
def timeout(duration, formula):
    def timeout_handler(signum, frame):
        raise Exception(f"'{formula}': timed out after {duration} seconds")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(duration)
    yield
    signal.alarm(0)

def eval_with_timeout(formula, max_time=3):
    try:
        with timeout(max_time, formula):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return eval(formula, {"__builtins__": {}}, {})
    except Exception as e:
        signal.alarm(0)
        # print(f"Warning: Failed to eval {formula}, exception: {e}") # it's ok ignore wrong calculator usage
        return None

def use_calculator(expr):
    """
    Evaluate a Python expression safely.
    Supports both math expressions and string operations like .count()
    """
    # Remove commas from numbers
    expr = expr.replace(",", "")

    # Check if it's a pure math expression (old behavior)
    if all([x in "0123456789*+-/.() " for x in expr]):
        if "**" in expr:  # disallow power operator
            return None
        return eval_with_timeout(expr)

    # Check if it's a string operation we support
    # Allow: strings (single/double quotes), .count(), letters, numbers, spaces, parens
    allowed_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ "
    if not all([x in allowed_chars for x in expr]):
        return None

    # Disallow dangerous patterns
    dangerous_patterns = ['__', 'import', 'exec', 'eval', 'compile', 'open', 'file',
                         'input', 'raw_input', 'globals', 'locals', 'vars', 'dir',
                         'getattr', 'setattr', 'delattr', 'hasattr']
    expr_lower = expr.lower()
    if any(pattern in expr_lower for pattern in dangerous_patterns):
        return None

    # Only allow .count() method for now (can expand later)
    if '.count(' not in expr:
        return None

    # Evaluate with timeout
    return eval_with_timeout(expr)

# -----------------------------------------------------------------------------
class KVCache:
    """
    Works hand-in-hand with the GPT model to maintain the KV cache.
    Note that the .pos advances automatically after the last layer of the Transformer inserts.
    """

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers):
        # Each of K/V is of shape (B, H, T, D) and we have one per layer of the Transformer.
        self.kv_shape = (num_layers, 2, batch_size, num_heads, seq_len, head_dim)
        self.kv_cache = None
        self.pos = 0 # current position in time in the cache

    def reset(self):
        self.pos = 0

    def get_pos(self):
        return self.pos

    def prefill(self, other):
        """
        Prefill given another KV cache. Optionally expand along batch dim.
        This is used when we do batch 1 prefill and then want to generate
        multiple samples in parallel from there.
        """
        # 1) validate the shapes
        assert self.kv_cache is None, "Cannot prefill a non-empty KV cache"
        assert other.kv_cache is not None, "Cannot prefill with a None KV cache"
        for ix, (dim1, dim2) in enumerate(zip(self.kv_shape, other.kv_shape)):
            if ix in [0, 1, 3, 5]:
                # num_layers, batch_size, num_heads, head_dim must match
                assert dim1 == dim2, f"Dim {ix} mismatch: {dim1} != {dim2}"
            elif ix == 2:
                # batch_size can be expanded
                assert dim1 == dim2 or dim2 == 1, f"Batch dim mismatch: {dim1} != {dim2}"
            elif ix == 4:
                # seq_len: self must be longer than other
                assert dim1 >= dim2, f"Seq len mismatch: {dim1} < {dim2}"
        # 2) initialize the cache
        dtype, device = other.kv_cache.dtype, other.kv_cache.device
        self.kv_cache = torch.empty(self.kv_shape, dtype=dtype, device=device)
        # 3) copy the data over
        self.kv_cache[:, :, :, :, :other.pos, :] = other.kv_cache
        # 4) update the pos
        self.pos = other.pos

    def insert_kv(self, layer_idx, k, v):
        # Lazy initialize the cache here because we need to know the dtype/device
        if self.kv_cache is None:
            self.kv_cache = torch.empty(self.kv_shape, dtype=k.dtype, device=k.device)
        # Insert new keys/values to the cache and return the full cache so far
        B, H, T_add, D = k.size()
        t0, t1 = self.pos, self.pos + T_add
        # Dynamically grow the cache if needed
        if t1 > self.kv_cache.size(4):
            t_needed = t1 + 1024 # as much as we need plus buffer of 1024
            t_needed = (t_needed + 1023) & ~1023 # then round up to the nearest multiple of 1024
            additional_shape = list(self.kv_cache.shape)
            additional_shape[4] = t_needed - self.kv_cache.size(4)
            additional_cache = torch.empty(additional_shape, dtype=k.dtype, device=k.device)
            self.kv_cache = torch.cat([self.kv_cache, additional_cache], dim=4).contiguous()
            self.kv_shape = self.kv_cache.shape
        # Insert k, v into the cache
        self.kv_cache[layer_idx, 0, :, :, t0:t1] = k
        self.kv_cache[layer_idx, 1, :, :, t0:t1] = v
        # Return the full cached keys/values up to current position (as a view)
        key_view = self.kv_cache[layer_idx, 0, :, :, :t1]
        value_view = self.kv_cache[layer_idx, 1, :, :, :t1]
        # Increment pos after the last layer of the Transformer processes
        if layer_idx == self.kv_cache.size(0) - 1:
            self.pos = t1
        return key_view, value_view


# -----------------------------------------------------------------------------
@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """Sample a single next token from given logits of shape (B, vocab_size). Returns (B, 1)."""
    assert temperature >= 0.0, "temperature must be non-negative"
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k, dim=-1)
        vals = vals / temperature
        probs = F.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        return idx.gather(1, choice)
    else:
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=rng)

# -----------------------------------------------------------------------------

class RowState:
    # Per-row state tracking during generation
    def __init__(self, current_tokens=None):
        self.current_tokens = current_tokens or [] # Current token sequence for this row
        self.forced_tokens = deque() # Queue of tokens to force inject
        self.in_python_block = False # Whether we are inside a python block
        self.python_expr_tokens = [] # Tokens of the current python expression
        self.completed = False # Whether this row has completed generation
        # Structured output JSON tracking (initialized when needed)
        self.json_active = False
        self.json_validator = None

class JSONPrefixValidator:
    """
    Lightweight JSON prefix validator.
    Accepts characters if they can lead to a valid JSON value eventually.
    It tracks:
    - container stack (object/array)
    - expectation at current level (key/colon/value/comma_or_end)
    - string/escape/unicode-escape states
    - top-level completion
    - permissive atom parsing for numbers/literals (true/false/null)
    """
    def __init__(self, schema=None):
        self.stack = []  # 'object' or 'array'
        self.expect = 'value'  # expectation at current level
        self.in_string = False
        self.escape = False
        self.unicode_escape_remaining = 0
        self.string_is_key = False  # only meaningful when in_string started for object key
        self.parsing_atom = False   # parsing number or literal outside string
        self.top_complete = False
        self.schema = schema if isinstance(schema, dict) else None
        self.root_types = self._extract_types(self.schema) if self.schema else None

    def _snapshot(self):
        return (
            tuple(self.stack),
            self.expect,
            self.in_string,
            self.escape,
            self.unicode_escape_remaining,
            self.string_is_key,
            self.parsing_atom,
            self.top_complete,
        )

    def _restore(self, snapshot):
        (
            stack,
            self.expect,
            self.in_string,
            self.escape,
            self.unicode_escape_remaining,
            self.string_is_key,
            self.parsing_atom,
            self.top_complete,
        ) = snapshot
        self.stack = list(stack)

    @staticmethod
    def _is_whitespace(ch):
        return ch in ' \t\r\n'

    @staticmethod
    def _is_delim(ch):
        return ch in ',]}'

    @staticmethod
    def _is_atom_char(ch):
        # Accept letters/digits/signs/dot/exponent markers
        return ('a' <= ch <= 'z') or ('A' <= ch <= 'Z') or ('0' <= ch <= '9') or ch in '+-.eE'

    def _end_value(self):
        # After finishing a value (string/number/literal/object/array)
        if self.stack:
            top = self.stack[-1]
            self.expect = 'comma_or_end'
        else:
            # top-level value finished
            self.top_complete = True
            self.expect = None

    def _process_delim_after_atom(self, ch):
        # End atom and process delimiter char
        self.parsing_atom = False
        self._end_value()
        return self._apply_char(ch)

    def _apply_char(self, ch):
        # If JSON already complete, only allow whitespace
        if self.top_complete:
            return self._is_whitespace(ch)

        # Inside string processing
        if self.in_string:
            if self.unicode_escape_remaining > 0:
                # Expect hex digit
                is_hex = ch.isdigit() or ('a' <= ch.lower() <= 'f')
                if not is_hex:
                    return False
                self.unicode_escape_remaining -= 1
                return True
            if self.escape:
                if ch == 'u':
                    self.unicode_escape_remaining = 4
                else:
                    # Accept common escapes
                    if ch not in '"\\/bfnrt':
                        return False
                self.escape = False
                return True
            if ch == '\\':
                self.escape = True
                return True
            if ch == '"':
                # End string
                self.in_string = False
                if self.string_is_key:
                    # keys only allowed when expecting key_or_end
                    if self.expect != 'key_or_end':
                        return False
                    self.expect = 'colon'
                    self.string_is_key = False
                else:
                    # string as value
                    if self.expect not in ('value', 'value_or_end'):
                        return False
                    self._end_value()
                return True
            # Regular string content (accept anything except unescaped control chars)
            # For simplicity, accept any non-control char
            return True

        # Outside string
        if self.parsing_atom:
            if self._is_delim(ch) or self._is_whitespace(ch):
                # atom ends before this delimiter/space; process delimiter in this step
                return self._process_delim_after_atom(ch)
            # Continue atom
            if not self._is_atom_char(ch):
                return False
            return True

        # Skip whitespace
        if self._is_whitespace(ch):
            return True

        # Structural and starting tokens
        if ch == '{':
            if self.expect not in ('value', 'value_or_end'):
                return False
            self.stack.append('object')
            self.expect = 'key_or_end'
            return True
        if ch == '[':
            if self.expect not in ('value', 'value_or_end'):
                return False
            self.stack.append('array')
            self.expect = 'value_or_end'
            return True
        if ch == '}':
            if not self.stack or self.stack[-1] != 'object':
                return False
            if self.expect not in ('key_or_end', 'comma_or_end'):
                return False
            self.stack.pop()
            self._end_value()
            return True
        if ch == ']':
            if not self.stack or self.stack[-1] != 'array':
                return False
            if self.expect not in ('value_or_end', 'comma_or_end'):
                return False
            self.stack.pop()
            self._end_value()
            return True
        if ch == ':':
            if self.expect != 'colon':
                return False
            self.expect = 'value'
            return True
        if ch == ',':
            if self.expect != 'comma_or_end':
                return False
            if not self.stack:
                return False
            top = self.stack[-1]
            if top == 'object':
                self.expect = 'key_or_end'
            else:
                self.expect = 'value_or_end'
            return True
        if ch == '"':
            if self.expect == 'key_or_end':
                self.in_string = True
                self.string_is_key = True
                return True
            if self.expect in ('value', 'value_or_end'):
                self.in_string = True
                self.string_is_key = False
                return True
            return False

        # Start of atom (number or literal)
        if self.expect in ('value', 'value_or_end'):
            if ch in '-0123456789tfn':
                self.parsing_atom = True
                return True
            return False

        return False

    def would_accept(self, s):
        snap = self._snapshot()
        # If a schema with root type is provided, cheaply gate by the first non-space char
        if self.schema and self.root_types and not self.stack and not self.in_string and self.expect in ('value', 'value_or_end'):
            # Determine candidate top-level type from the start of s
            stripped = s.lstrip()
            if stripped:
                ch0 = stripped[0]
                cand_type = None
                if ch0 == '{':
                    cand_type = 'object'
                elif ch0 == '[':
                    cand_type = 'array'
                elif ch0 == '"':
                    cand_type = 'string'
                elif ch0 in '-0123456789':
                    # could be number/integer; allow if either is permitted
                    cand_type = 'number' if 'number' in self.root_types or 'integer' in self.root_types else 'number'
                elif ch0 in 'tTfF':
                    cand_type = 'boolean'
                elif ch0 in 'nN':
                    cand_type = 'null'
                if cand_type is not None and cand_type not in self.root_types:
                    return False
        ok = True
        for ch in s:
            if not self._apply_char(ch):
                ok = False
                break
        self._restore(snap)
        return ok

    def update(self, s):
        for ch in s:
            if not self._apply_char(ch):
                return False
        return True

    # -----------------------------------------------------------------------------
    # Minimal JSON Schema validation (subset)
    def _type_matches(self, value, type_name):
        if type_name == "object":
            return isinstance(value, dict)
        if type_name == "array":
            return isinstance(value, list)
        if type_name == "string":
            return isinstance(value, str)
        if type_name == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if type_name == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if type_name == "boolean":
            return isinstance(value, bool)
        if type_name == "null":
            return value is None
        return True

    def _extract_types(self, schema):
        t = schema.get("type")
        if t is None:
            return None
        if isinstance(t, str):
            return {t}
        if isinstance(t, list):
            return set(t)
        return None

    def _validate(self, value, schema):
        # Only a small subset: type, properties, required, additionalProperties, items
        if not isinstance(schema, dict):
            return True, None
        types = self._extract_types(schema)
        if types is not None:
            if not any(self._type_matches(value, t) for t in types):
                return False, f"type mismatch: expected {types}"
        if isinstance(value, dict):
            props = schema.get("properties", {})
            required = schema.get("required", [])
            additional = schema.get("additionalProperties", True)
            # required keys
            for key in required:
                if key not in value:
                    return False, f"missing required property: {key}"
            # properties validation
            for k, v in value.items():
                if k in props:
                    ok, err = self._validate(v, props[k])
                    if not ok:
                        return False, f"property '{k}': {err}"
                else:
                    if additional is False:
                        return False, f"additional property not allowed: {k}"
                    # if additional is dict (schema), validate against it
                    if isinstance(additional, dict):
                        ok, err = self._validate(v, additional)
                        if not ok:
                            return False, f"property '{k}': {err}"
        if isinstance(value, list):
            items = schema.get("items")
            if isinstance(items, dict):
                for i, elem in enumerate(value):
                    ok, err = self._validate(elem, items)
                    if not ok:
                        return False, f"items[{i}]: {err}"
        return True, None

    def validate_final(self, value):
        if self.schema is None:
            return True, None
        return self._validate(value, self.schema)

EXAMPLE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "email": {"type": "string"},
    },
    "additionalProperties": False,
    "required": ["name", "age", "email"],
}

class Engine:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer # needed for tool use

    @torch.inference_mode()
    def generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42, is_structed_output=True, json_schema=None):
        """Same as generate, but does single prefill and then clones the KV cache."""

        print(f"tokens: {tokens}")
        assert isinstance(tokens, list) and isinstance(tokens[0], int), "expecting list of ints"
        device = self.model.get_device()
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)

        # Get the special tokens we need to coordinate the tool use state machine
        get_special = lambda s: self.tokenizer.encode_special(s)
        python_start = get_special("<|python_start|>")
        python_end = get_special("<|python_end|>")
        output_start = get_special("<|output_start|>")
        output_end = get_special("<|output_end|>")
        assistant_end = get_special("<|assistant_end|>") # if sampled, ends row
        bos = self.tokenizer.get_bos_token_id() # if sampled, ends row

        # Initialize JSON structured output validators if requested and prompt ends with assistant_start
        json_mode_initial_active = False
        if is_structed_output:
            try:
                json_mode_initial_active = (len(tokens) > 0 and tokens[-1] == self.tokenizer.encode_special("<|assistant_start|>"))
                json_schema_formatted =f"The result should conform to the following JSON schema: {json.dumps(json_schema, indent=2)}" if json_schema is not None else ""
                tokens = tokens + self.tokenizer.encode(f"Please output a JSON object in answer to the user's question. {json_schema_formatted}")
            except Exception:
                json_mode_initial_active = False

        # 1) Run a batch 1 prefill of the prompt tokens
        m = self.model.config
        kv_model_kwargs = {"num_heads": m.n_kv_head, "head_dim": m.n_embd // m.n_head, "num_layers": m.n_layer}
        kv_cache_prefill = KVCache(
            batch_size=1,
            seq_len=len(tokens),
            **kv_model_kwargs,
        )
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        logits = self.model.forward(ids, kv_cache=kv_cache_prefill)
        logits = logits[:, -1, :]
        # Constrained sampling helpers: build full-vocab mask and apply it to logits
        def _build_allowed_mask(validator, allow_ids_bypass=None, vocab_size=None):
            # Use provided vocab_size when masking per-row; fall back to current logits' vocab
            if vocab_size is None:
                vocab_size = logits.size(-1)
            allow = [False] * vocab_size
            for tid in range(vocab_size):
                if allow_ids_bypass and tid in allow_ids_bypass:
                    allow[tid] = True
                    continue
                try:
                    tok = self.tokenizer.id_to_token(tid)
                except Exception:
                    tok = ""
                allow[tid] = validator.would_accept(tok)
            return torch.tensor(allow, dtype=torch.bool, device=device)

        # Prefill step sampling (B=1)
        if json_mode_initial_active:
            validator = JSONPrefixValidator(schema=json_schema)
            bypass_ids = {assistant_end, bos}
            allowed_mask = _build_allowed_mask(validator, allow_ids_bypass=bypass_ids, vocab_size=logits.size(-1))
            masked_logits = logits.clone()
            masked_logits[:, ~allowed_mask] = -float('inf')
            if torch.isneginf(masked_logits).all():
                masked_logits = logits
            next_ids = sample_next_token(masked_logits, rng, temperature, top_k)  # (B, 1)
            print(f"next_ids: {next_ids}")
        else:
            next_ids = sample_next_token(logits, rng, temperature, top_k)  # (B, 1)
        sampled_tokens = next_ids[:, 0].tolist()

        # 2) Replicate the KV cache for each sample/row
        kv_length_hint = (len(tokens) + max_tokens) if max_tokens is not None else self.model.config.sequence_len
        kv_cache_decode = KVCache(
            batch_size=num_samples,
            seq_len=kv_length_hint,
            **kv_model_kwargs,
        )
        kv_cache_decode.prefill(kv_cache_prefill)
        del kv_cache_prefill # no need to keep this memory around

        # 3) Initialize states for each sample
        row_states = [RowState(tokens.copy()) for _ in range(num_samples)]
        if is_structed_output:
            for rs in row_states:
                rs.json_active = json_mode_initial_active
                rs.json_validator = JSONPrefixValidator(schema=json_schema) if json_mode_initial_active else None

        # 4) Main generation loop
        num_generated = 0
        first_iteration = True
        while True:
            # Stop condition: we've reached max tokens
            if max_tokens is not None and num_generated >= max_tokens:
                break
            # Stop condition: all rows are completed
            if all(state.completed for state in row_states):
                break

            # Get sampled tokens - either from prefill or from forward pass
            if first_iteration:
                # Use the tokens we already sampled from prefill
                sampled_tokens = [sampled_tokens[0]] * num_samples  # Broadcast first token to all rows
                # TODO: we should sample a token for each row instead of broadcasting
                first_iteration = False
            else:
                # Forward the model and get the next token for each row
                logits = self.model.forward(ids, kv_cache=kv_cache_decode)  # (B, T, vocab_size)
                logits = logits[:, -1, :]  # (B, vocab_size) at last time step
                # If structured output is enabled and any row is active, mask non-conforming tokens to -inf
                if is_structed_output and any(rs.json_active for rs in row_states):
                    sampled_tokens = []
                    bypass_ids = {assistant_end, bos}
                    for i, rs in enumerate(row_states):
                        row_logits = logits[i:i+1, :]
                        if rs.json_active and rs.json_validator is not None:
                            allowed_mask = _build_allowed_mask(
                                rs.json_validator,
                                allow_ids_bypass=bypass_ids,
                                vocab_size=row_logits.size(-1),
                            )
                            row_masked = row_logits.clone()
                            row_masked[:, ~allowed_mask] = -float('inf')
                            if torch.isneginf(row_masked).all():
                                row_masked = row_logits
                            next_id = sample_next_token(row_masked, rng, temperature, top_k)
                            print(f"next_id: {next_id}")
                        else:
                            # Unconstrained for this row
                            if temperature == 0.0:
                                next_id = torch.argmax(row_logits, dim=-1, keepdim=True)
                            else:
                                row_probs = F.softmax(row_logits / max(temperature, 1e-8), dim=-1)
                                next_id = torch.multinomial(row_probs, num_samples=1, generator=rng)
                        sampled_tokens.append(next_id.item())
                else:
                    next_ids = sample_next_token(logits, rng, temperature, top_k)  # (B, 1)
                    sampled_tokens = next_ids[:, 0].tolist()

            # Process each row: choose the next token, update state, optional tool use
            token_column = [] # contains the next token id along each row
            token_masks = [] # contains the mask (was it sampled (1) or forced (0)?) along each row
            for i, state in enumerate(row_states):
                # Select the next token in this row
                is_forced = len(state.forced_tokens) > 0 # are there tokens waiting to be forced in deque?
                token_masks.append(0 if is_forced else 1) # mask is 0 if forced, 1 if sampled
                next_token = state.forced_tokens.popleft() if is_forced else sampled_tokens[i]
                token_column.append(next_token)
                # Update the state of this row to include the next token
                state.current_tokens.append(next_token)
                # On <|assistant_end|> or <|bos|>, mark the row as completed
                if next_token == assistant_end or next_token == bos:
                    state.completed = True
                # Handle tool logic
                if next_token == python_start:
                    state.in_python_block = True
                    state.python_expr_tokens = []
                elif next_token == python_end and state.in_python_block:
                    state.in_python_block = False
                    if state.python_expr_tokens:
                        expr = self.tokenizer.decode(state.python_expr_tokens)
                        result = use_calculator(expr)
                        if result is not None:
                            result_tokens = self.tokenizer.encode(str(result))
                            state.forced_tokens.append(output_start)
                            state.forced_tokens.extend(result_tokens)
                            state.forced_tokens.append(output_end)
                    state.python_expr_tokens = []
                elif state.in_python_block:
                    state.python_expr_tokens.append(next_token)
                # Update JSON validator state if active
                if is_structed_output:
                    # Activate JSON mode if we just emitted assistant_start
                    if not state.json_active and next_token == self.tokenizer.encode_special("<|assistant_start|>"):
                        state.json_active = True
                        state.json_validator = JSONPrefixValidator(schema=json_schema)
                    elif state.json_active and state.json_validator is not None:
                        try:
                            tok_str = self.tokenizer.id_to_token(next_token)
                        except Exception:
                            tok_str = ""
                        # Update validator; if it fails, deactivate to avoid getting stuck
                        if not state.json_validator.update(tok_str):
                            state.json_active = False
                        else:
                            # If JSON object/array is completed at top-level, force assistant_end next
                            if state.json_validator.top_complete:
                                state.json_active = False
                                state.json_validator = None
                                state.forced_tokens.append(assistant_end)

            # Yield the token column
            yield token_column, token_masks
            num_generated += 1
            # Prepare ids for next iteration
            ids = torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1)

    def generate_batch(self, tokens, num_samples=1, **kwargs):
        """
        Non-streaming batch generation that just returns the final token sequences.
        Returns a list of token sequences (list of lists of ints).
        Terminal tokens (assistant_end, bos) are not included in the results.
        """
        assistant_end = self.tokenizer.encode_special("<|assistant_end|>")
        bos = self.tokenizer.get_bos_token_id()
        results = [tokens.copy() for _ in range(num_samples)]
        masks = [[0] * len(tokens) for _ in range(num_samples)]
        completed = [False] * num_samples
        for token_column, token_masks in self.generate(tokens, num_samples, **kwargs):
            for i, (token, mask) in enumerate(zip(token_column, token_masks)):
                if not completed[i]:
                    if token == assistant_end or token == bos:
                        completed[i] = True
                    else:
                        results[i].append(token)
                        masks[i].append(mask)
            # Stop if all rows are completed
            if all(completed):
                break
        return results, masks


if __name__ == "__main__":
    """
    Quick inline test to make sure that the naive/slow model.generate function
    is equivalent to the faster Engine.generate function here.
    """
    import time
    # init compute
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init()
    # load the model and tokenizer
    model, tokenizer, meta = load_model("base", device, phase="eval")
    bos_token_id = tokenizer.get_bos_token_id()
    # common hyperparameters
    kwargs = dict(max_tokens=64, temperature=0.0)
    # set the starting prompt
    prompt_tokens = tokenizer.encode("The chemical formula of water is", prepend=bos_token_id)
    # generate the reference sequence using the model.generate() function
    generated_tokens = []
    torch.cuda.synchronize()
    t0 = time.time()
    stream = model.generate(prompt_tokens, **kwargs)
    for token in stream:
        generated_tokens.append(token)
        chunk = tokenizer.decode([token])
        print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Reference time: {t1 - t0:.2f}s")
    reference_ids = generated_tokens
    # generate tokens with Engine
    generated_tokens = []
    engine = Engine(model, tokenizer)
    stream = engine.generate(prompt_tokens, num_samples=1, **kwargs) # note: runs in fp32
    torch.cuda.synchronize()
    t0 = time.time()
    for token_column, token_masks in stream:
        token = token_column[0] # only print out the first row
        generated_tokens.append(token)
        chunk = tokenizer.decode([token])
        print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Engine time: {t1 - t0:.2f}s")
    # compare the two sequences
    for i in range(len(reference_ids)):
        if reference_ids[i] != generated_tokens[i]:
            print(f"Mismatch at {i}: {reference_ids[i]} != {generated_tokens[i]}")
            break
    print(f"Match: {reference_ids == generated_tokens}")
