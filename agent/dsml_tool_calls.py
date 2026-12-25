"""Recovery of DeepSeek DSML tool calls that arrive as assistant *text*.

DeepSeek V3.2+/V4-family models serialise tool calls in DSML (DeepSeek Markup
Language) in addition to OpenAI's structured ``tool_calls`` field.  The markup
opens each call with an ``invoke`` tag carrying a ``name`` attribute and nests
``parameter`` tags (each with a ``name`` attribute and a ``string`` flag that
says whether the body is a raw string or JSON) inside it.  The tag prefix is
the DeepSeek special-token fragment ``DSML`` wrapped in full-width bars.

Normally the serving stack converts that back into structured calls.  When it
does not, the markup lands in ``message.content`` with ``finish_reason`` set to
``stop`` (observed on a small but steady share of tool-bearing DeepSeek V4
requests -- see sgl-project/sglang#39632, anomalyco/opencode#24566).  Hermes
then treats it as the model's final answer and posts raw markup to the user.

Relays (sub2api and friends) make it worse: they strip the ``DSML`` token but
leave the tag skeleton behind, so real-world payloads look like a bare tool
name tag followed by bare parameter tags, with the DSML tokens surviving only
on some closing tags.

:func:`extract_dsml_tool_calls` handles both shapes and returns OpenAI-format
tool-call dicts plus the residue with all DSML scaffolding removed.
:func:`strip_dsml_markup` is the no-parse fallback used as a final scrub so raw
markup can never reach a user-visible channel.

Everything here is pure and never raises on malformed input: a payload that
cannot be parsed degrades to "no calls, markup stripped".
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

logger = logging.getLogger(__name__)

# A tag is anything between angle brackets that holds no nested angle brackets.
# Bounded to keep pathological inputs cheap.
_TAG_RE = re.compile(r"<[^<>]{0,600}?>", re.DOTALL)

# Attribute extraction inside a tag body.
_NAME_ATTR_RE = re.compile(r"""\bname\s*=\s*["']([^"']*)["']""", re.I)
_STRING_ATTR_RE = re.compile(r"""\bstring\s*=\s*["']([^"']*)["']""", re.I)

# Full-width bars (U+FF5C) plus ASCII pipe used in the DSML token.
_BARS_RE = re.compile("[｜|]")

# A bare (attribute-less) tag body that is a plausible tool name.
_BARE_NAME_RE = re.compile(r"^[a-z_][a-z0-9_.\-]*$")

# Keywords that mark a tag as DSML scaffolding once bars/space are normalised.
_INVOKE_KEYS = ("invoke",)
_PARAM_KEYS = ("parameter", "param")
_BLOCK_KEYS = ("tool_calls", "toolcalls", "tool_call")

_TRUEISH = ("true", "1", "yes")


def _norm(inner: str) -> str:
    """Lower-case, bar-stripped, space-stripped form used for classification."""
    return _BARS_RE.sub("", inner).replace(" ", "").lower()


def _classify(inner: str) -> str | None:
    """Return 'block' | 'invoke' | 'param' | None for a tag body.

    Order matters: a parameter tag is checked before the generic DSML fallback
    so ``DSMLparameter`` lands on 'param', not 'block'.
    """
    n = _norm(inner)
    has_dsml = "dsml" in n
    if any(k in n for k in _BLOCK_KEYS) or (has_dsml and "calls" in n):
        return "block"
    if any(k in n for k in _PARAM_KEYS):
        return "param"
    if any(k in n for k in _INVOKE_KEYS):
        return "invoke"
    # Any other tag carrying the DSML token is unbranded scaffolding (relays
    # strip the token asymmetrically, leaving e.g. a bare closing 'calls' tag).
    if has_dsml:
        return "block"
    return None


def looks_like_dsml_tool_markup(text: str) -> bool:
    """Cheap gate: does ``text`` contain DSML scaffolding at all?

    Used to decide whether the expensive tokeniser is worth running.  True for
    both the well-formed form and the relay-mangled form.
    """
    if not isinstance(text, str) or "<" not in text:
        return False
    if "DSML" in text or "dsml" in text:
        return True
    # Mangled form: bare parameter tag with a name attribute.
    return bool(re.search(r"""<parameter\s+name\s*=\s*["']""", text, re.I))


def _coerce(value: str, string_attr: str | None) -> Any:
    """Turn a parameter body into a JSON-serialisable value.

    ``string="true"`` means the body is a raw string and must be taken
    verbatim.  Otherwise the body is expected to be JSON (numbers, booleans,
    arrays, objects); when it is not valid JSON the raw string is kept, which
    is what shell-command bodies and the relay-mangled shape need.
    """
    if string_attr is not None and string_attr.strip().lower() in _TRUEISH:
        return value
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        pass
    try:
        return json.loads(value.strip())
    except (ValueError, TypeError):
        return value


def _parse_invokes(
    text: str, tokens: list[re.Match]
) -> tuple[list[dict], list[tuple[int, int]], list[str]]:
    """Walk ``tokens`` and build OpenAI tool calls + scaffolding spans to drop.

    Third return value is every parameter *body* seen, including bodies from
    calls that never got a name (truncated streams); the caller uses it to
    recognise payloads that are pure scaffolding with no prose.
    """
    calls: list[dict] = []
    remove: list[tuple[int, int]] = []
    bodies: list[str] = []

    def _attr(match_text: str, regex: re.Pattern) -> str | None:
        m = regex.search(match_text)
        return m.group(1) if m else None

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        raw = tok.group(0)
        inner = raw[2:-1] if raw.startswith("</") else raw[1:-1]
        close = raw.startswith("</")
        kind = _classify(inner)

        is_open = not close and not raw.endswith("/>")

        # --- well-formed invoke opener -----------------------------------
        name: str | None = None
        if is_open and kind == "invoke":
            name = _attr(inner, _NAME_ATTR_RE)
            if not name:
                # '<｜DSML｜invoke>' with no name — could be '<｜DSML｜invoke
                # name=terminal' mangled; take a trailing bare identifier.
                bare = _BARE_NAME_RE.match(_norm(inner.replace("invoke", "")))
                name = bare.group(0) if bare else None

        # --- relay-mangled invoke opener: a bare tag like '<terminal>' -----
        if name is None and is_open and kind is None:
            bare = _BARE_NAME_RE.match(_norm(inner))
            if bare:
                # Only treat it as an invoke opener when a parameter tag
                # follows immediately — otherwise it is ordinary prose markup.
                nxt = tokens[i + 1] if i + 1 < n else None
                if nxt is not None:
                    n_raw = nxt.group(0)
                    n_inner = n_raw[2:-1] if n_raw.startswith("</") else n_raw[1:-1]
                    if not n_raw.startswith("</") and _classify(n_inner) == "param":
                        name = bare.group(0)

        if not name:
            if kind == "param" and not close and not raw.endswith("/>"):
                # Orphan parameter element — the stream was truncated before its
                # invoke opener arrived. Drop the whole element and remember the
                # body so the caller can tell scaffolding from real prose.
                k = i + 1
                while k < n:
                    tk_raw = tokens[k].group(0)
                    tk_inner = tk_raw[2:-1] if tk_raw.startswith("</") else tk_raw[1:-1]
                    if tk_raw.startswith("</") and _classify(tk_inner) == "param":
                        break
                    k += 1
                bodies.append(text[tok.end(): tokens[k].start() if k < n else len(text)])
                remove.append((tok.start(), tokens[k].end() if k < n else len(text)))
                i = (k + 1) if k < n else k
                continue
            if kind in ("invoke", "param", "block"):
                remove.append((tok.start(), tok.end()))
            i += 1
            continue

        params: dict[str, Any] = {}
        j = i + 1
        while j < n:
            tj = tokens[j]
            tj_raw = tj.group(0)
            tj_inner = tj_raw[2:-1] if tj_raw.startswith("</") else tj_raw[1:-1]
            tj_close = tj_raw.startswith("</")
            tj_kind = _classify(tj_inner)

            if tj_close and tj_kind in ("invoke", "block"):
                break
            if not tj_close and tj_kind == "invoke":
                break  # next call starts; leave it for the outer loop
            if not tj_close and not tj_raw.endswith("/>") and tj_kind == "param":
                pname = _attr(tj_inner, _NAME_ATTR_RE)
                string_attr = _attr(tj_inner, _STRING_ATTR_RE)
                # Body runs to the matching param close tag (or end of text).
                k = j + 1
                while k < n:
                    tk_raw = tokens[k].group(0)
                    tk_inner = tk_raw[2:-1] if tk_raw.startswith("</") else tk_raw[1:-1]
                    if tk_raw.startswith("</") and _classify(tk_inner) == "param":
                        break
                    k += 1
                body_end = tokens[k].start() if k < n else len(text)
                value = text[tj.end():body_end]
                if pname:
                    params[pname] = _coerce(value, string_attr)
                bodies.append(value)
                # Drop the whole parameter element: open tag, body, close tag.
                remove.append((tj.start(), tokens[k].end() if k < n else len(text)))
                j = (k + 1) if k < n else k
                continue
            if tj_kind in ("param", "block", "invoke"):
                remove.append((tj.start(), tj.end()))
            j += 1

        calls.append({
            "id": f"dsml_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": name.strip(),
                "arguments": json.dumps(params, ensure_ascii=False),
            },
        })
        remove.append((tok.start(), tok.end()))
        i = j if j > i else i + 1

    return calls, remove, bodies


def _apply_removals(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    out: list[str] = []
    cursor = 0
    for start, end in merged:
        if cursor < start:
            out.append(text[cursor:start])
        cursor = max(cursor, end)
    out.append(text[cursor:])
    cleaned = "".join(out)
    # Removing a block usually leaves the blank lines that surrounded it behind.
    # Collapse runs of blanks (don't drop them all — the model's paragraph
    # breaks in any surviving prose should stay intact).
    cleaned = re.sub(r"[ \t]*\n(?:[ \t]*\n)+", "\n\n", cleaned)
    return cleaned.strip()


def _close_json_prefix(prefix: str) -> str | None:
    """Close a truncated JSON prefix (mid-string allowed) into valid JSON.

    String-aware: only the prefix's own open braces/brackets are closed, in
    stack order, and a dangling backslash escape at the cut is dropped.  Returns
    None when the text cannot be made valid JSON by appending closers only.
    """
    out: list[str] = []
    stack: list[str] = []
    in_string = False
    i, n = 0, len(prefix)
    while i < n:
        ch = prefix[i]
        if in_string:
            if ch == "\\":
                if i + 1 < n:
                    out.append(prefix[i:i + 2])
                    i += 2
                    continue
                i += 1  # dangling escape at the cut
                continue
            if ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                stack.append("}")
            elif ch == "[":
                stack.append("]")
            elif ch in "}]":
                if not stack or stack[-1] != ch:
                    return None
                stack.pop()
        out.append(ch)
        i += 1
    if not stack and not in_string:
        return prefix
    if in_string:
        out.append('"')
    body = "".join(out).rstrip()
    if body.endswith(","):
        body = body[:-1].rstrip()
    if body.endswith(":"):
        return None
    return body + "".join(reversed(stack))


def _dsml_tail_params(text: str, first_idx: int, tokens: list[re.Match]) -> dict[str, Any]:
    """Collect ``<parameter name=...>`` values from ``tokens[first_idx:]``."""
    params: dict[str, Any] = {}
    j, n = first_idx, len(tokens)
    while j < n:
        tj = tokens[j]
        raw = tj.group(0)
        if raw.startswith("</") or raw.endswith("/>"):
            j += 1
            continue
        inner = raw[1:-1]
        if _classify(inner) != "param":
            j += 1
            continue
        pname = _NAME_ATTR_RE.search(inner)
        sattr = _STRING_ATTR_RE.search(inner)
        k = j + 1
        while k < n:
            tk = tokens[k].group(0)
            tk_inner = tk[2:-1] if tk.startswith("</") else tk[1:-1]
            if tk.startswith("</") and _classify(tk_inner) == "param":
                break
            k += 1
        body_end = tokens[k].start() if k < n else len(text)
        if pname:
            params[pname.group(1)] = _coerce(
                text[tj.end():body_end], sattr.group(1) if sattr else None
            )
        j = (k + 1) if k < n else k
    return params


def repair_dsml_arguments(raw_args: str) -> str | None:
    """Repair a structured tool call's arguments string that DSML got spliced into.

    Observed on DeepSeek V4: a call starts as OpenAI argument JSON and then
    switches to DSML mid-payload — ``{"command": "ls</parameter>
    <parameter name="timeout" string="false">120</parameter></invoke>
    </｜DSML｜calls>``.  The JSON prefix is closed (string-aware) and the DSML
    parameter tags that follow are parsed and merged so the call runs with all
    of its arguments instead of being dropped as unrepairable.

    Returns a JSON object string, or None when the payload carries no DSML
    scaffolding or cannot be reconstructed into a JSON object.
    """
    if not isinstance(raw_args, str) or not raw_args.strip():
        return None
    if not ("DSML" in raw_args or "dsml" in raw_args
            or "<parameter" in raw_args or "</parameter>" in raw_args):
        return None
    tokens = list(_TAG_RE.finditer(raw_args))
    if not tokens:
        return None
    first_idx = None
    for idx, tok in enumerate(tokens):
        raw_tok = tok.group(0)
        inner = raw_tok[2:-1] if raw_tok.startswith("</") else raw_tok[1:-1]
        if _classify(inner) is not None:
            first_idx = idx
            break
    if first_idx is None:
        return None

    prefix = raw_args[:tokens[first_idx].start()].strip()
    base: dict[str, Any] = {}
    if prefix:
        if prefix[0] != "{":
            return None
        closed = _close_json_prefix(prefix)
        if closed is None:
            return None
        try:
            parsed = json.loads(closed)
        except (ValueError, TypeError):
            return None
        if not isinstance(parsed, dict):
            return None
        base = parsed

    tail_params = _dsml_tail_params(raw_args, first_idx, tokens)
    if not base and not tail_params:
        return None
    merged = dict(base)
    for key, value in tail_params.items():
        merged.setdefault(key, value)
    return json.dumps(merged, ensure_ascii=False)


def extract_dsml_tool_calls(text: str) -> tuple[list[dict], str]:
    """Parse DSML tool calls out of ``text``.

    Returns ``(calls, cleaned_text)`` where ``calls`` is a list of OpenAI-format
    tool-call dicts (``{"id", "type", "function": {"name", "arguments"}}``) and
    ``cleaned_text`` is ``text`` with all DSML scaffolding removed.  Never
    raises; unparseable payloads yield ``([], text)`` or ``([], stripped)``.
    """
    if not isinstance(text, str) or not text.strip():
        return [], text if isinstance(text, str) else ""

    tokens = list(_TAG_RE.finditer(text))
    if not tokens:
        return [], text

    try:
        calls, remove, bodies = _parse_invokes(text, tokens)
    except Exception:  # defensive: a parser bug must never kill the turn
        calls, remove, bodies = [], [], []

    if calls:
        return calls, _apply_removals(text, remove)

    # No call survived. Scrub the scaffolding anyway so the markup cannot reach
    # the user, then decide what (if anything) of the payload is prose.
    if "DSML" in text or "dsml" in text:
        drop = [
            (t.start(), t.end())
            for t in tokens
            if _classify(t.group(0)[2:-1] if t.group(0).startswith("</") else t.group(0)[1:-1])
        ]
        cleaned = _apply_removals(text, drop + remove)
        # Nothing but scaffolding and parameter bodies means the stream was
        # truncated mid-call and there is no prose to show: report empty so the
        # caller's empty-response recovery runs instead of echoing a stray
        # file path to the user.
        residue = cleaned
        for body in bodies:
            if body and body.strip():
                residue = residue.replace(body, "")
        if not residue.strip():
            return [], ""
        return [], cleaned
    return [], text


def strip_dsml_markup(text: str) -> str:
    """Remove DSML scaffolding from ``text`` without trying to build calls.

    Final-scrub safety net for every user-visible surface.  Values that lived
    inside parameter tags are kept as plain text so no information is lost when
    the calls themselves cannot be recovered.
    """
    if not isinstance(text, str) or ("DSML" not in text and "dsml" not in text
                                     and "parameter name=" not in text):
        return text
    _, cleaned = extract_dsml_tool_calls(text)
    return cleaned


def _build_tool_call(call_id: str, name: str, arguments: str):
    """Build an OpenAI tool-call object (attribute access: ``.function.name``)."""
    try:
        from openai.types.chat.chat_completion_message_tool_call import (
            ChatCompletionMessageToolCall,
            Function,
        )
        return ChatCompletionMessageToolCall(  # type: ignore[call-arg]
            id=call_id,
            call_id=call_id,
            response_item_id=None,
            type="function",
            function=Function(name=name, arguments=arguments),
        )
    except Exception:
        # Fallback keeps the attribute contract the conversation loop relies on
        # (``tc.id``, ``tc.function.name``, ``tc.function.arguments``).
        from types import SimpleNamespace
        return SimpleNamespace(
            id=call_id,
            call_id=call_id,
            response_item_id=None,
            type="function",
            function=SimpleNamespace(name=name, arguments=arguments),
        )


# How much non-markup reasoning text may follow the last DSML block and still
# count as "the model's current intent" rather than stale thought / replayed
# transcript earlier in the reasoning stream.
_REASONING_TAIL_SLACK_CHARS = 1500


def _last_dsml_block_start(text: str) -> int | None:
    """Index of the opening tag of the FINAL DSML call block in ``text``.

    Thinking-mode streams can hold several attempts (the model retrying calls
    that were never executed).  Only the last block is the current intent, so
    recovery reads from here to the end.  Handles the well-formed
    ``DSML calls`` block and the relay-mangled bare ``invoke`` / tool-name
    shapes.
    """
    if not isinstance(text, str) or not looks_like_dsml_tool_markup(text):
        return None
    tokens = list(_TAG_RE.finditer(text))
    last_block: int | None = None
    last_start: int | None = None
    for i, tok in enumerate(tokens):
        raw = tok.group(0)
        if raw.startswith("</"):
            continue
        inner = raw[1:-1]
        kind = _classify(inner)
        if kind == "block":
            last_block = i
            last_start = i
        elif kind == "invoke":
            last_start = i
        elif kind is None and _BARE_NAME_RE.match(_norm(inner)):
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            if nxt is not None:
                n_raw = nxt.group(0)
                if not n_raw.startswith("</") and _classify(n_raw[1:-1]) == "param":
                    last_start = i
    if last_start is None:
        return None
    start_idx = last_start
    if last_block is not None and last_block < last_start:
        between = tokens[last_block + 1:last_start]
        closed = any(
            t.group(0).startswith("</") and _classify(t.group(0)[2:-1]) == "block"
            for t in between
        )
        if not closed:
            start_idx = last_block
    return tokens[start_idx].start()


def _reasoning_field_texts(assistant_message) -> list[tuple[str, str]]:
    """Every reasoning carrier on ``assistant_message`` as (field, text)."""
    out: list[tuple[str, str]] = []

    def _add(field: str, value) -> None:
        if isinstance(value, str) and value.strip() and all(value != t for _, t in out):
            out.append((field, value))

    for field in ("reasoning_content", "reasoning"):
        _add(field, getattr(assistant_message, field, None))
    extra = getattr(assistant_message, "model_extra", None)
    if isinstance(extra, dict):
        for field in ("reasoning_content", "reasoning"):
            _add(f"model_extra.{field}", extra.get(field))
    for detail in getattr(assistant_message, "reasoning_details", None) or []:
        if isinstance(detail, dict):
            for key in ("thinking", "summary", "content", "text"):
                if isinstance(detail.get(key), str) and detail[key].strip():
                    _add(f"reasoning_details.{key}", detail[key])
                    break
    return out


def _set_message_field(assistant_message, field: str, value) -> None:
    try:
        if field.startswith("model_extra."):
            assistant_message.model_extra[field.split(".", 1)[1]] = value
        else:
            setattr(assistant_message, field, value)
    except Exception:
        if not field.startswith("model_extra."):
            try:
                object.__setattr__(assistant_message, field, value)
            except Exception:
                pass


def _recover_dsml_from_reasoning(assistant_message) -> int:
    """Recover DSML tool calls the model wrote inside its reasoning channel.

    DeepSeek thinking mode sometimes streams the whole DSML call as reasoning
    text with no structured ``tool_calls`` and ``finish_reason="stop"``.  The
    call never runs, and the model then believes its tools returned nothing.
    Only the final block near the end of the reasoning is executed; a block
    buried earlier is stale thought or replayed transcript and is skipped.
    """
    for field, text in _reasoning_field_texts(assistant_message):
        start = _last_dsml_block_start(text)
        if start is None:
            continue
        raw_calls, cleaned_tail = extract_dsml_tool_calls(text[start:])
        if len(cleaned_tail.strip()) > _REASONING_TAIL_SLACK_CHARS:
            continue
        built = [
            _build_tool_call(c["id"], c["function"]["name"], c["function"]["arguments"])
            for c in raw_calls
            if c.get("function", {}).get("name")
        ]
        if not built:
            continue
        # Scrub every block in the field, not just the recovered one: earlier
        # retry attempts stay in the replayed reasoning and teach the model to
        # keep writing DSML.
        _set_message_field(assistant_message, field, strip_dsml_markup(text))
        _set_message_field(assistant_message, "tool_calls", built)
        logger.info(
            "Recovered %d DeepSeek DSML tool call(s) from assistant reasoning (%s)",
            len(built), field,
        )
        return len(built)
    return 0


def _scrub_dsml_from_reasoning(assistant_message) -> None:
    """Drop DSML scaffolding from the reasoning fields (replay hygiene).

    DeepSeek thinking mode writes the DSML call into its reasoning even when
    the structured ``tool_calls`` are present.  Left there, the markup is
    replayed back on the next turn and the model imitates the pattern, which
    is how the reasoning-only variant starts.  The calls are already
    structured, so only the markup is removed.
    """
    for field, text in _reasoning_field_texts(assistant_message):
        if not looks_like_dsml_tool_markup(text):
            continue
        cleaned = strip_dsml_markup(text)
        if cleaned != text:
            _set_message_field(assistant_message, field, cleaned)


def recover_dsml_tool_calls(assistant_message) -> int:
    """Rewrite DSML tool calls on ``assistant_message`` in place.

    ``assistant_message`` is an OpenAI ``ChatCompletionMessage`` (anything with
    ``content`` / ``tool_calls`` attributes).  No-op when it already carries
    structured ``tool_calls``.  Checks ``content`` first, then the reasoning
    fields (``reasoning_content`` / ``reasoning`` / ``reasoning_details``) —
    DeepSeek thinking mode can emit the DSML call inside its thinking instead
    of the content channel.  Recovered calls are assigned to ``.tool_calls``
    and the markup is removed from the field it came from.

    Returns the number of calls recovered (0 when nothing changed).  Never
    raises: a parse failure must not break the turn.
    """
    try:
        if getattr(assistant_message, "tool_calls", None):
            _scrub_dsml_from_reasoning(assistant_message)
            return 0

        content = getattr(assistant_message, "content", None)
        if isinstance(content, list):
            content = "".join(
                part.get("text") or ""
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        if isinstance(content, str) and content.strip() and looks_like_dsml_tool_markup(content):
            raw_calls, cleaned = extract_dsml_tool_calls(content)
            if cleaned != content:
                try:
                    assistant_message.content = cleaned
                except Exception:
                    object.__setattr__(assistant_message, "content", cleaned)

            built = [
                _build_tool_call(c["id"], c["function"]["name"], c["function"]["arguments"])
                for c in raw_calls
                if c.get("function", {}).get("name")
            ]
            if built:
                try:
                    assistant_message.tool_calls = built
                except Exception:
                    object.__setattr__(assistant_message, "tool_calls", built)
                return len(built)
            # Markup scrubbed but nothing recoverable (truncated stream) — fall
            # through: the reasoning channel may hold the real call.

        return _recover_dsml_from_reasoning(assistant_message)
    except Exception:
        logger.debug("DSML tool-call recovery failed", exc_info=True)
        return 0
