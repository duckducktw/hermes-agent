from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ATTACH_SOCK = Path("/tmp/zen-agent-attach.sock")


def _sock_for(session: str) -> Path:
    safe = "".join(c if (c.isalnum() or c in "_.-") else "_" for c in (session or "default"))[:40]
    # Attach mode is ONE daemon (his real, signed-in Zen on marionette 2828) listening on
    # /tmp/zen-agent-attach.sock. Resolving only the per-session path made the tool report
    # "browser daemon did not come up" (and fall back to a logged-out clone) while a healthy
    # daemon was running; zen.py also symlinks each session name to it for older clients.
    return ATTACH_SOCK if ATTACH_SOCK.is_socket() else Path(f"/tmp/zen-agent-{safe or 'default'}.sock")
ZEN_SCRIPT = Path.home() / ".hermes" / "scripts" / "zen.py"
VENV_PY = Path.home() / ".hermes" / "hermes-agent" / "venv" / "bin" / "python"


# ------------------------------------------------------------------ transport
def _call(cmd: str, args: dict | None = None, timeout: float = 180,
          session: str = "default") -> dict:
    args = dict(args or {})
    args.setdefault("session", session)
    sock = _sock_for(session)
    if not sock.exists():
        return {"ok": False, "err": "browser daemon not running"}
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(sock))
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


def _ensure_daemon(headless: bool, session: str = "default") -> dict:
    st = _call("ping", timeout=4, session=session)
    if st.get("ok"):
        return st
    if not ZEN_SCRIPT.is_file():
        return {"ok": False, "err": f"{ZEN_SCRIPT} missing"}
    cmd = [_python_for_daemon(), str(ZEN_SCRIPT), "--session", session, "start"]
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
        st = _call("ping", timeout=3, session=session)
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
    if out.get("forms") is not None:
        info = out["forms"]
        for f in info.get("forms", []):
            lines.append(f"[form {f['index']}] {f['method']} {f['action']}")
            for fld in f["fields"]:
                tag = " (hidden)" if fld.get("hidden") else ""
                dec = f"  decoded={fld['decoded']!r}" if fld.get("decoded") else ""
                lines.append(f"   {fld['type']:9} {fld['name']:24} = {fld['value']!r}{tag}{dec}")
        for img in info.get("captchaImages", []):
            lines.append(f"[captcha img] {img['w']}x{img['h']} alt={img['alt']!r} {img['src']}")
    if out.get("value") is not None:
        lines.append(json.dumps(out["value"], ensure_ascii=False)[:4000])
    if out.get("msg"):
        lines.append(out["msg"] + (f"  <{out.get('url', '')}>" if out.get("url") else ""))
    if out.get("path"):
        lines.append(out["path"])
    return "\n".join(lines)




_ACTIONS = {
    "open": lambda a: ("open", {"url": a.get("url", "")}),
    "see": lambda a: ("see", {"max": a.get("max", 220)}),
    "click": lambda a: ("click", {"ref": a.get("ref"), "text": a.get("text"),
                                  "selector": a.get("selector"), "aria": a.get("aria")}),
    "type": lambda a: ("type", {"ref": a.get("ref"), "text": a.get("text", ""),
                                "selector": a.get("selector"),
                                "secret_file": a.get("secret_file"),
                                "enter": bool(a.get("enter"))}),
    "press": lambda a: ("press", {"key": a.get("key", "ENTER")}),
    "read": lambda a: ("read", {"max": a.get("max", 6000)}),
    "find": lambda a: ("find", {"text": a.get("text", ""), "max": 10}),
    "wait": lambda a: ("wait", {"seconds": 2, "for": a.get("wait_for"),
                                "url_contains": a.get("wait_url"),
                                "timeout": a.get("timeout_s", 20)}),
    "shot": lambda a: ("shot", {"path": a.get("path")}),
    "tabs": lambda a: ("tabs", {"new": a.get("url"), "switch": a.get("tab"),
                                "close": bool(a.get("close"))}),
    "back": lambda a: ("back", {}),
    "forward": lambda a: ("forward", {}),
    "reload": lambda a: ("reload", {}),
    "eval": lambda a: ("eval", {"js": a.get("js", "return null")}),
    "forms": lambda a: ("forms", {}),
    "login": lambda a: ("login", {"secret_file": a.get("secret_file"), "user": a.get("user"),
                                  "user_file": a.get("user_file"), "submit": a.get("submit", False)}),
    "popup": lambda a: ("popup", {"timeout": a.get("timeout_s", 10)}),
    # one-shot page state (elements + text) — use this instead of shot→vision loops
    "state": lambda a: ("state", {"max": a.get("max", 40), "text_max": a.get("text_max", 1200)}),
    # element→element drag (HTML5 + pointer widgets); screenshot-guessing at sliders/kits is banned
    "drag": lambda a: ("drag", {"ref": a.get("ref"), "to_ref": a.get("to_ref"),
                                "selector": a.get("selector"), "to_selector": a.get("to_selector")}),
    # canvas / map / grid work — viewport CSS pixels, no DOM to click
    "mouse": lambda a: ("mouse", {"kind": a.get("kind") or "click", "x": a.get("x", 0),
                                  "y": a.get("y", 0), "x2": a.get("x2"), "y2": a.get("y2")}),
    "wheel": lambda a: ("wheel", {"dy": a.get("dy", 0), "x": a.get("x"), "y": a.get("y")}),
    "keys": lambda a: ("keys", {"keys": a.get("keys") or []}),
}


def _status(session: str = "default") -> str:
    """Daemon/browser readiness, without booting anything."""
    st = _call("ping", timeout=5, session=session)
    if st.get("ok"):
        return f"daemon up, browser {'ready' if st.get('ready') else 'not started'}"
    return "daemon down (it starts automatically on the next action)"


def run_action(action: str, **kw) -> str:
    """Execute ONE browser step against the Zen daemon and return text for the model."""
    args = dict(kw)
    step = (action or "").strip().lower()
    session = str(kw.pop("session", "") or "default")
    if step == "status":
        return _status(session)
    if step not in _ACTIONS:
        return f"ERROR: unknown action {action!r}; use one of {sorted(_ACTIONS)} or status"
    up = _ensure_daemon(bool(args.get("headless")), session)
    if not up.get("ok"):
        return f"ERROR: {up.get('err')}"
    cmd, cmd_args = _ACTIONS[step](args)
    if cmd == "open" and not cmd_args.get("url"):
        return "ERROR: open needs a url"
    call_timeout = float(args.get("timeout_s") or 180)
    if cmd == "wait":
        # the socket must outlive the condition wait, or a normal timeout looks like a crash
        call_timeout = max(call_timeout, float(cmd_args.get("timeout") or 20) + 15)
    out = _call(cmd, cmd_args, timeout=call_timeout, session=session)
    return _render(out)


def driver_available() -> bool:
    return ZEN_SCRIPT.is_file() and VENV_PY.is_file()
