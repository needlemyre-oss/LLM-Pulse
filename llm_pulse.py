#!/usr/bin/env python3
"""llm-pulse: find, inspect and benchmark the local LLM servers on your box.

Zero dependencies. Talks to Ollama natively and to anything that speaks the
OpenAI API (LM Studio, llama.cpp server, vLLM, LocalAI, Jan, KoboldCpp, ...).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

__version__ = "0.1.0"

# (display name, default port, API flavour)
KNOWN_SERVERS = [
    ("Ollama", 11434, "ollama"),
    ("LM Studio", 1234, "openai"),
    ("llama.cpp / LocalAI", 8080, "openai"),
    ("vLLM", 8000, "openai"),
    ("Jan", 1337, "openai"),
    ("text-generation-webui", 5000, "openai"),
    ("KoboldCpp", 5001, "openai"),
]

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
DEFAULT_PROMPT = "Write a short story about a robot who learns to paint."

# --------------------------------------------------------------------------- #
# Tiny terminal helpers
# --------------------------------------------------------------------------- #
_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def bold(s: str) -> str:
    return _c("1", s)


def dim(s: str) -> str:
    return _c("2", s)


def green(s: str) -> str:
    return _c("32", s)


def red(s: str) -> str:
    return _c("31", s)


def yellow(s: str) -> str:
    return _c("33", s)


def cyan(s: str) -> str:
    return _c("36", s)


def bar(fraction: float, width: int = 20) -> str:
    fraction = max(0.0, min(1.0, fraction))
    filled = round(fraction * width)
    return "█" * filled + "░" * (width - filled)


def human_bytes(n: Optional[float]) -> str:
    """Decimal units, to match `ollama list`."""
    if n is None:
        return "?"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
@dataclass
class Server:
    name: str
    url: str
    flavour: str  # "ollama" | "openai"
    version: Optional[str] = None
    latency_ms: float = 0.0
    models: List[dict] = field(default_factory=list)  # {"name", "size"}
    loaded: List[dict] = field(default_factory=list)  # {"name", "size", "size_vram"}


def _get_json(url: str, timeout: float):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _probe_ollama(base: str, timeout: float) -> Server:
    t0 = time.perf_counter()
    ver = _get_json(base + "/api/version", timeout)
    latency = (time.perf_counter() - t0) * 1000
    if not isinstance(ver, dict) or "version" not in ver:
        raise ValueError("not an Ollama server")
    tags = _get_json(base + "/api/tags", timeout * 4)
    models = [{"name": m.get("name"), "size": m.get("size")} for m in tags.get("models", [])]
    loaded: List[dict] = []
    try:
        ps = _get_json(base + "/api/ps", timeout * 4)
        loaded = [
            {"name": m.get("name"), "size": m.get("size"), "size_vram": m.get("size_vram")}
            for m in ps.get("models", [])
        ]
    except Exception:  # older Ollama builds have no /api/ps
        pass
    return Server("Ollama", base, "ollama", str(ver["version"]), round(latency, 1), models, loaded)


def _probe_openai(base: str, timeout: float) -> Server:
    t0 = time.perf_counter()
    data = _get_json(base + "/v1/models", timeout)
    latency = (time.perf_counter() - t0) * 1000
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        raise ValueError("not an OpenAI-style server")
    models = [{"name": m.get("id"), "size": None} for m in data["data"] if isinstance(m, dict)]
    return Server("OpenAI-compatible", base, "openai", None, round(latency, 1), models)


def probe(name: Optional[str], base: str, flavour: str = "auto", timeout: float = 0.6) -> Optional[Server]:
    """Return a Server if `base` answers like an LLM server, else None."""
    base = base.rstrip("/")
    attempts = ["ollama", "openai"] if flavour == "auto" else [flavour]
    for kind in attempts:
        try:
            srv = _probe_ollama(base, timeout) if kind == "ollama" else _probe_openai(base, timeout)
        except Exception:  # a scanner treats every failure as "nothing here"
            continue
        if name:
            srv.name = name
        return srv
    return None


def scan(host: str = "127.0.0.1", timeout: float = 0.6, urls=()) -> List[Server]:
    if urls:
        jobs = [(None, u, "auto") for u in urls]
    else:
        jobs = [(n, f"http://{host}:{p}", f) for n, p, f in KNOWN_SERVERS]
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        found = list(pool.map(lambda j: probe(j[0], j[1], j[2], timeout), jobs))
    return [s for s in found if s]


def _int(x) -> Optional[int]:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def gpu_info() -> List[dict]:
    """NVIDIA via nvidia-smi, Apple Silicon via sysctl. Empty list if neither."""
    gpus: List[dict] = []
    exe = shutil.which("nvidia-smi")
    if exe:
        query = "name,memory.used,memory.total,utilization.gpu,temperature.gpu"
        try:
            out = subprocess.run(
                [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=4, check=False,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 5:
                gpus.append({
                    "name": parts[0],
                    "mem_used_mb": _int(parts[1]),
                    "mem_total_mb": _int(parts[2]),
                    "util_pct": _int(parts[3]),
                    "temp_c": _int(parts[4]),
                })
    elif platform.system() == "Darwin" and platform.machine() == "arm64":
        total = None
        try:
            raw = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2).stdout
            total = (_int(raw) or 0) // (1024 * 1024) or None
        except (OSError, subprocess.SubprocessError):
            pass
        gpus.append({
            "name": "Apple Silicon (unified memory)",
            "mem_used_mb": None, "mem_total_mb": total, "util_pct": None, "temp_c": None,
        })
    return gpus


# --------------------------------------------------------------------------- #
# Benchmarking
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    ttft_ms: float
    tokens: int
    tok_per_s: float
    total_s: float


def _post_stream(url: str, payload: dict, timeout: float):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _decode_rate(tokens: int, first: float, end: float) -> float:
    """Tokens/sec of the decode phase (the first token marks its start)."""
    return (tokens - 1) / (end - first) if tokens > 1 and end > first else 0.0


def _bench_ollama(base: str, model: str, prompt: str, max_tokens: int, timeout: float) -> Run:
    payload = {
        "model": model, "prompt": prompt, "stream": True,
        "options": {"num_predict": max_tokens, "temperature": 0},
    }
    t0 = time.perf_counter()
    first: Optional[float] = None
    final: dict = {}
    with _post_stream(base + "/api/generate", payload, timeout) as resp:
        for raw in resp:
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if obj.get("error"):
                raise RuntimeError(obj["error"])
            if first is None and (obj.get("response") or obj.get("thinking")):
                first = time.perf_counter()
            if obj.get("done"):
                final = obj
                break
    end = time.perf_counter()
    first = first or end
    tokens = int(final.get("eval_count") or 0)
    eval_s = (final.get("eval_duration") or 0) / 1e9
    tps = tokens / eval_s if eval_s > 0 else _decode_rate(tokens, first, end)
    return Run(round((first - t0) * 1000, 1), tokens, round(tps, 1), round(end - t0, 2))


def _bench_openai(base: str, model: str, prompt: str, max_tokens: int, timeout: float) -> Run:
    payload = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first: Optional[float] = None
    chunks = 0
    usage_tokens: Optional[int] = None
    with _post_stream(base + "/v1/chat/completions", payload, timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if isinstance(obj.get("usage"), dict):
                usage_tokens = obj["usage"].get("completion_tokens") or usage_tokens
            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    chunks += 1
                    if first is None:
                        first = time.perf_counter()
    end = time.perf_counter()
    first = first or end
    tokens = int(usage_tokens or chunks)
    return Run(
        round((first - t0) * 1000, 1), tokens,
        round(_decode_rate(tokens, first, end), 1), round(end - t0, 2),
    )


def run_once(server: Server, model: str, prompt: str, max_tokens: int, timeout: float = 300) -> Run:
    fn = _bench_ollama if server.flavour == "ollama" else _bench_openai
    return fn(server.url, model, prompt, max_tokens, timeout)


def describe_error(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = json.loads(exc.read().decode("utf-8", "replace"))
            err = body.get("error", body) if isinstance(body, dict) else body
            if isinstance(err, dict):
                err = err.get("message", err)
            return f"HTTP {exc.code}: {err}"
        except Exception:
            return f"HTTP {exc.code}: {exc.reason}"
    return str(exc) or exc.__class__.__name__


def pick_target(servers: List[Server], model: Optional[str] = None) -> Optional[Tuple[Server, str]]:
    """Choose what to benchmark: the requested model, else whatever is already loaded."""
    if model:
        for s in servers:
            if any(m["name"] == model for m in s.models):
                return s, model
        return (servers[0], model) if servers else None  # some servers load on demand
    for s in servers:
        if s.loaded:
            return s, s.loaded[0]["name"]
    for s in servers:
        chat = [m for m in s.models if m["name"] and "embed" not in m["name"].lower()]
        if chat:
            return s, chat[0]["name"]
    return None


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_scan(host: str, servers: List[Server], gpus: List[dict], searched: List[str]) -> str:
    out = [f"{bold('llm-pulse')} {dim(__version__)}  {dim('·')}  scanning {host}", ""]
    if not servers:
        out.append(yellow("No local LLM servers found."))
        out.append(dim("Start one (e.g. `ollama serve`), or aim at another box with --host / --url."))
    for s in servers:
        ver = f" v{s.version}" if s.version else ""
        out.append(f"{green('●')} {bold(s.name)}{ver}  {cyan(s.url)}  {dim(f'{s.latency_ms:g} ms')}")
        if s.models:
            width = min(40, max(len(str(m["name"])) for m in s.models))
            out.append(f"    {dim('models')}  {len(s.models)} available")
            for m in s.models[:12]:
                size = human_bytes(m["size"]) if m["size"] else ""
                out.append(f"      {str(m['name']):<{width}}  {dim(size)}")
            if len(s.models) > 12:
                out.append(dim(f"      … +{len(s.models) - 12} more"))
        else:
            out.append(f"    {dim('models')}  none")
        for m in s.loaded:
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            where = f"{round(100 * vram / size)}% GPU" if size else "in memory"
            out.append(f"    {dim('loaded')}  {m['name']}  {dim(human_bytes(size) + ' · ' + where)}")
        out.append("")
    if searched:
        out.append(dim("not running: " + ", ".join(searched)))
        out.append("")
    if gpus:
        out.append(bold("GPU"))
        for g in gpus:
            used, total = g.get("mem_used_mb"), g.get("mem_total_mb")
            line = f"  {g['name']}"
            if used is not None and total:
                line += f"  {bar(used / total, 16)} {used / 1024:.1f}/{total / 1024:.1f} GB"
            elif total:
                line += f"  {total / 1024:.0f} GB"
            if g.get("util_pct") is not None:
                line += f"  {g['util_pct']}% util"
            if g.get("temp_c") is not None:
                line += f"  {g['temp_c']}°C"
            out.append(line)
    return "\n".join(out).rstrip()


def render_bench(server: Server, model: str, runs: List[Run], max_tokens: int, warmup: bool) -> str:
    best = max((r.tok_per_s for r in runs), default=0) or 1
    out = [
        f"{bold('llm-pulse bench')}  {dim('·')}  {bold(model)} on {server.name} {dim(server.url)}",
        dim(f"{len(runs)} runs, up to {max_tokens} tokens each" + (", after a warm-up" if warmup else "")),
        "",
        f"  {dim('run   ttft         tokens   tok/s')}",
    ]
    for i, r in enumerate(runs, 1):
        out.append(
            f"  {i:<5} {r.ttft_ms:>7.0f} ms   {r.tokens:>6}   {r.tok_per_s:>6.1f}   {cyan(bar(r.tok_per_s / best, 24))}"
        )
    if runs:
        avg = sum(r.tok_per_s for r in runs) / len(runs)
        ttft = sum(r.ttft_ms for r in runs) / len(runs)
        out += ["", f"  {bold(f'{avg:.1f} tok/s')} avg  {dim('·')}  {best:.1f} best  {dim('·')}  {ttft:.0f} ms avg time-to-first-token"]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_scan(args) -> int:
    servers = scan(args.host, args.timeout, args.url)
    gpus = gpu_info() if (not args.url and args.host in LOCAL_HOSTS) else []
    if args.json:
        print(json.dumps({"host": args.host, "servers": [asdict(s) for s in servers], "gpus": gpus}, indent=2))
    else:
        up = {s.name for s in servers}
        searched = [f"{n} :{p}" for n, p, _ in KNOWN_SERVERS if n not in up] if not args.url else []
        print(render_scan(args.host, servers, gpus, searched))
    return 0 if servers else 1


def cmd_bench(args) -> int:
    servers = scan(args.host, args.timeout, args.url)
    target = pick_target(servers, args.model)
    if not target:
        print("error: no server with a usable model found (try --url / --model)", file=sys.stderr)
        return 2
    server, model = target
    warmup = not args.no_warmup
    runs: List[Run] = []
    show_progress = sys.stderr.isatty() and not args.json
    try:
        if warmup:
            if show_progress:
                sys.stderr.write(dim("warming up…\r"))
                sys.stderr.flush()
            run_once(server, model, "Say hi.", 8, args.request_timeout)
        for i in range(args.runs):
            if show_progress:
                sys.stderr.write(dim(f"run {i + 1}/{args.runs}…      \r"))
                sys.stderr.flush()
            runs.append(run_once(server, model, args.prompt, args.tokens, args.request_timeout))
    except Exception as exc:  # network, HTTP and server-side errors all end the run
        if show_progress:
            sys.stderr.write(" " * 30 + "\r")
        print(f"error: benchmark failed on {server.name} ({model}): {describe_error(exc)}", file=sys.stderr)
        return 2
    if show_progress:
        sys.stderr.write(" " * 30 + "\r")
    if args.json:
        speeds = [r.tok_per_s for r in runs]
        print(json.dumps({
            "server": {"name": server.name, "url": server.url, "flavour": server.flavour},
            "model": model,
            "runs": [asdict(r) for r in runs],
            "summary": {
                "avg_tok_per_s": round(sum(speeds) / len(speeds), 1) if speeds else 0,
                "best_tok_per_s": max(speeds, default=0),
                "avg_ttft_ms": round(sum(r.ttft_ms for r in runs) / len(runs), 1) if runs else 0,
            },
        }, indent=2))
    else:
        print(render_bench(server, model, runs, args.tokens, warmup))
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _add_common(p: argparse.ArgumentParser, sub: bool) -> None:
    # Subparser defaults are suppressed so `llm-pulse --json scan` and
    # `llm-pulse scan --json` both work.
    S = argparse.SUPPRESS
    p.add_argument("--host", default=S if sub else "127.0.0.1",
                   help="machine to scan on the default ports (default: 127.0.0.1)")
    p.add_argument("--url", action="append", default=S if sub else [], metavar="URL",
                   help="probe this base URL instead of the defaults (repeatable)")
    p.add_argument("--timeout", type=float, default=S if sub else 0.6,
                   help="per-probe timeout in seconds (default: 0.6)")
    p.add_argument("--json", action="store_true", default=S if sub else False,
                   help="machine-readable output, handy for scripts and agents")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-pulse",
        description="Find, inspect and benchmark your local LLM servers.",
    )
    parser.add_argument("--version", action="version", version=f"llm-pulse {__version__}")
    _add_common(parser, sub=False)
    subs = parser.add_subparsers(dest="cmd", metavar="{scan,bench}")

    p_scan = subs.add_parser("scan", help="list running servers, models and GPUs (default)")
    _add_common(p_scan, sub=True)

    p_bench = subs.add_parser("bench", help="measure tokens/sec and time-to-first-token")
    _add_common(p_bench, sub=True)
    p_bench.add_argument("-m", "--model", help="model to test (default: the loaded one, else the first)")
    p_bench.add_argument("-n", "--runs", type=int, default=3, help="measured runs (default: 3)")
    p_bench.add_argument("--tokens", type=int, default=128, help="max tokens per run (default: 128)")
    p_bench.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt to send")
    p_bench.add_argument("--no-warmup", action="store_true", help="skip the warm-up request")
    p_bench.add_argument("--request-timeout", type=float, default=300, help="seconds per request (default: 300)")
    return parser


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # block chars on legacy Windows consoles
        except (AttributeError, ValueError):
            pass
    if os.name == "nt":
        os.system("")  # enables ANSI escapes in Windows terminals
    args = build_parser().parse_args(argv)
    try:
        return cmd_bench(args) if args.cmd == "bench" else cmd_scan(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
