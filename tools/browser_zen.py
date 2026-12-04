"""browser_zen — drive 烤鴨's real Zen browser, one action per call.

Why this exists: Hermes' stock browser is ``browser_exec`` (browser-use / CDP over a
headless Chromium). Two things 烤鴨 needs that it does not give:

* **His own browser, headed.** The window is Zen on his desktop, so he can watch the
  steps, log in by hand, or take over mid-task. Login state comes from a clone of his
  real Zen profile (cookies/cert9/key4/extensions), so GitHub / Google / panels are
  already signed in.
* **Not looking like an automation client.** ``dom.webdriver.enabled=false`` in the
  daemon makes ``navigator.webdriver`` report false at the engine level, and a small
  shim re-applied after each navigation covers the prototype read.

Shape: ONE tool, ONE action per call (open → see → click 12 → see …). ``see`` returns
numbered interactive elements; refs belong to the last ``see`` and reset on navigation.
That mirrors ego-lite's agent model: snapshot with refs, single action, snapshot again —
instead of a throwaway script that nobody can watch or resume.

The browser itself lives in a long-lived daemon (``~/.hermes/scripts/zen.py _serve``)
so the WebDriver survives between tool calls; this module is the tool-facing client.

Anti-detection lives in the daemon, not here: ``dom.webdriver.enabled=false`` plus a
temporary extension (``~/.zen-agent-ext``) that DELETES ``navigator.webdriver`` in the
page's MAIN world at ``document_start``. Verified on bot.sannysoft.com: WebDriver (New)
= missing (passed), WebDriver Advanced = passed.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

SOCK = Path("/tmp/zen-agent.sock")
ZEN_SCRIPT = Path.home() / ".hermes" / "scripts" / "zen.py"
VENV_PY = Path.home() / ".hermes" / "hermes-agent" / "venv" / "bin" / "python"


# ------------------------------------------------------------------ transport
def _call(cmd: str, args: dict | None = None, timeout: float = 180) -> dict:
    if not SOCK.exists():
        return {"ok": False, "err": "browser daemon not running"}
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(SOCK))
        s.sendall((json.dumps({"cmd": cmd, "args": args or {}}, ensure_ascii=False) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf or b"{}")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "err": f"{type(exc).__name__}: {exc}"}
    finally:
        s.close()


def _python_for_daemon() -> str:
    """The venv python (selenium lives there); never the bare system one."""
    return str(VENV_PY if VENV_PY.is_file() else Path(sys.executable))


def _ensure_daemon(headless: bool) -> dict:
    st = _call("ping", timeout=4)
    if st.get("ok"):
        return st
    if not ZEN_SCRIPT.is_file():
        return {"ok": False, "err": f"{ZEN_SCRIPT} missing"}
    cmd = [_python_for_daemon(), str(ZEN_SCRIPT), "_serve"]
    if headless:
        cmd.append("--headless")
    env = dict(os.environ)
    env.setdefault("DISPLAY", ":0")
    env.setdefault("WAYLAND_DISPLAY", "wayland-0")
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    for _ in range(60):
        time.sleep(0.5)
        st = _call("ping", timeout=3)
        if st.get("ok"):
            return st
    return {"ok": False, "err": "browser daemon did not come up (see ~/.hermes/logs/zen-agent.log)"}


# ------------------------------------------------------------------ rendering
def _render(out: dict) -> str:
    if not out.get("ok"):
        return f"ERROR: {out.get('err')}"
    lines: list[str] = []
    if out.get("snapshot"):
        snap = out["snapshot"]
        lines.append(f"# {snap.get('title', '')}  <{snap.get('url', '')}>  ({snap.get('count', 0)} elements)")
        lines.extend(snap.get("lines", []))
    if out.get("text") is not None:
        lines.append(f"# {out.get('title', '')}  <{out.get('url', '')}>  ({out.get('total', 0)} chars)")
        lines.append(out["text"])
    if out.get("matches") is not None:
        lines.append(f"# {len(out['matches'])} match(es) in <{out.get('url', '')}>")
        for m in out["matches"]:
            lines.append(f"{m['n']}. <{m['tag']}> shown={m['shown']} {m['text']}")
    if out.get("tabs") is not None:
        for t in out["tabs"]:
            lines.append(f"{'*' if t['active'] else ' '}{t['n']}. {t['title'][:60]} <{t['url'][:90]}>")
    if out.get("value") is not None:
        lines.append(json.dumps(out["value"], ensure_ascii=False)[:4000])
    if out.get("msg"):
        lines.append(out["msg"] + (f"  <{out.get('url', '')}>" if out.get("url") else ""))
    if out.get("path"):
        lines.append(out["path"])
    return "\n".join(lines)


SCHEMA = {
    "name": "browser_zen",
    "description": (
        "Drive 烤鴨's real Zen browser (headed, his logins, not detectable as WebDriver). "
        "ONE action per call — go open -> see -> click/type -> see. `see` returns numbered "
        "interactive elements; refs belong to the LAST see and go stale after navigation. "
        "Prefer this over browser_exec for anything on a live site: it is visible on his "
        "desktop and he can take over. Actions: open, see, click, type, press, read, find, "
        "wait, shot, tabs, back, forward, reload, eval, status."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["open", "see", "click", "type", "press", "read", "find", "wait",
                         "shot", "tabs", "back", "forward", "reload", "eval", "status"],
                "description": "The single step to perform.",
            },
            "url": {"type": "string", "description": "open: URL to load. tabs: --new URL."},
            "ref": {"type": "integer", "description": "click/type: element number from the last `see`."},
            "text": {"type": "string",
                     "description": "type: text to enter. click: fallback text match when ref is omitted. find: text to locate."},
            "key": {"type": "string", "description": "press: key name (ENTER, TAB, ESCAPE, ...)."},
            "js": {"type": "string", "description": "eval: JS expression; return a JSON-able value."},
            "path": {"type": "string", "description": "shot: screenshot path (default /tmp/zen-<ts>.png)."},
            "max": {"type": "integer", "description": "see: max elements (default 220). read: max chars (default 6000)."},
            "enter": {"type": "boolean", "description": "type: press Enter after typing."},
            "wait_for": {"type": "string", "description": "wait: text to wait for (default: fixed sleep)."},
            "timeout_s": {"type": "integer", "description": "wait/overall timeout seconds (default 20 for wait, 180 per call)."},
            "headless": {"type": "boolean", "description": "Start the browser without a window (only if no DISPLAY)."},
        },
        "required": ["action"],
    },
}

_ACTIONS = {
    "open": lambda a: ("open", {"url": a.get("url", "")}),
    "see": lambda a: ("see", {"max": a.get("max", 220)}),
    "click": lambda a: ("click", {"ref": a.get("ref"), "text": a.get("text")}),
    "type": lambda a: ("type", {"ref": a.get("ref"), "text": a.get("text", ""),
                                "enter": bool(a.get("enter"))}),
    "press": lambda a: ("press", {"key": a.get("key", "ENTER")}),
    "read": lambda a: ("read", {"max": a.get("max", 6000)}),
    "find": lambda a: ("find", {"text": a.get("text", ""), "max": 10}),
    "wait": lambda a: ("wait", {"seconds": 2, "for": a.get("wait_for"),
                                "timeout": a.get("timeout_s", 20)}),
    "shot": lambda a: ("shot", {"path": a.get("path")}),
    "tabs": lambda a: ("tabs", {"new": a.get("url")}),
    "back": lambda a: ("back", {}),
    "forward": lambda a: ("forward", {}),
    "reload": lambda a: ("reload", {}),
    "eval": lambda a: ("eval", {"js": a.get("js", "return null")}),
}


def browser_zen(action: str = "", **kw) -> str:
    """Tool handler: one browser step, returns text for the model."""
    args = dict(kw)
    args["action"] = action
    step = (action or "").strip().lower()

    if step == "status":
        st = _call("ping", timeout=5)
        if st.get("ok"):
            return f"daemon up, browser {'ready' if st.get('ready') else 'not started'}"
        return "daemon down (it starts automatically on the next action)"

    if step not in _ACTIONS:
        return f"ERROR: unknown action {action!r}; use one of {sorted(_ACTIONS)} or status"

    up = _ensure_daemon(bool(args.get("headless")))
    if not up.get("ok"):
        return f"ERROR: {up.get('err')}"

    cmd, cmd_args = _ACTIONS[step](args)
    if cmd == "open" and not cmd_args.get("url"):
        return "ERROR: open needs a url"
    out = _call(cmd, cmd_args, timeout=float(args.get("timeout_s") or 180))
    return _render(out)


def browser_zen_available() -> bool:
    """Available when the Zen driver script and selenium venv exist."""
    return ZEN_SCRIPT.is_file() and VENV_PY.is_file()


# Registration is what makes this a Hermes tool rather than a script.
from tools.registry import registry  # noqa: E402


registry.register(
    name="browser_zen",
    toolset="browser",
    schema=SCHEMA,
    handler=lambda args, **kw: browser_zen(
        action=args.get("action", ""),
        **{k: v for k, v in args.items() if k != "action"},
    ),
    check_fn=browser_zen_available,
    emoji="🌐",
)
