# llm-pulse

**One command to see every local LLM server on your machine (or homelab), what's loaded, and how fast it actually runs.**

Zero dependencies. One file. Works with Ollama, LM Studio, llama.cpp, vLLM, LocalAI, Jan, KoboldCpp and anything else that speaks the OpenAI API.

```text
$ llm-pulse
llm-pulse 0.1.0  ·  scanning 127.0.0.1

● Ollama v0.5.7  http://127.0.0.1:11434  4.1 ms
    models  3 available
      qwen2.5-coder:7b         4.7 GB
      llama3.2:3b              2.0 GB
      nomic-embed-text:latest  274.0 MB
    loaded  qwen2.5-coder:7b  5.6 GB · 100% GPU

● LM Studio  http://127.0.0.1:1234  1.2 ms
    models  1 available
      deepseek-r1-distill-qwen-14b

not running: llama.cpp / LocalAI :8080, vLLM :8000, Jan :1337, text-generation-webui :5000, KoboldCpp :5001

GPU
  NVIDIA GeForce RTX 4090  ███████░░░░░░░░░ 10.8/24.0 GB  3% util  41°C
```

```text
$ llm-pulse bench
llm-pulse bench  ·  qwen2.5-coder:7b on Ollama http://127.0.0.1:11434
3 runs, up to 128 tokens each, after a warm-up

  run   ttft         tokens   tok/s
  1         142 ms      128    118.4   ████████████████████████
  2         139 ms      128    117.9   ███████████████████████░
  3         141 ms      128    118.1   ████████████████████████

  118.1 tok/s avg  ·  118.4 best  ·  141 ms avg time-to-first-token
```

> The numbers above are an example. Run it on your own hardware and drop a screenshot in here.

## Why

Running local models means juggling servers, ports, and "wait, is that model actually on the GPU?" `llm-pulse` answers that in under a second, and gives you a repeatable tokens/sec number so you can compare quantizations, models, or backends without eyeballing a stopwatch.

## Install

```bash
pip install git+https://github.com/<your-username>/llm-pulse
```

Or just grab the file. It only uses the standard library (Python 3.9+):

```bash
curl -O https://raw.githubusercontent.com/<your-username>/llm-pulse/main/llm_pulse.py
python llm_pulse.py
```

## Usage

```bash
llm-pulse                       # scan default ports, list models, show GPU
llm-pulse bench                 # benchmark whatever model is loaded
llm-pulse bench -m llama3.2:3b -n 5 --tokens 256
llm-pulse --host 192.168.1.50   # scan another machine on your network
llm-pulse scan --url http://box:8080 --url http://box:11434
llm-pulse scan --json           # machine-readable
```

| Flag | Applies to | What it does |
| --- | --- | --- |
| `--host HOST` | all | Machine to scan on the default ports (default `127.0.0.1`) |
| `--url URL` | all | Probe specific base URLs instead of the defaults (repeatable, auto-detects Ollama vs OpenAI-style) |
| `--json` | all | JSON on stdout |
| `--timeout S` | all | Per-probe timeout, default `0.6` |
| `-m, --model` | bench | Model to test (default: the loaded one, else the first non-embedding model) |
| `-n, --runs` | bench | Measured runs, default `3` |
| `--tokens` | bench | Max tokens per run, default `128` |
| `--prompt` | bench | Custom prompt |
| `--no-warmup` | bench | Skip the warm-up request (you'll then measure model load time in the first run) |

### Use it from scripts and agents

Every command has `--json`, and `scan` exits `0` if it found a server and `1` if not, so it drops straight into shell scripts, cron jobs, CI, or an agent's tool belt:

```bash
# pick the first available model for a script
MODEL=$(llm-pulse scan --json | jq -r '.servers[0].models[0].name')

# fail a deploy if the inference box is down
llm-pulse scan --host 10.0.0.12 --json > /dev/null || echo "LLM box is down"

# track speed over time
llm-pulse bench --json | jq '.summary.avg_tok_per_s'
```

## What it detects

| Server | Default port | API used |
| --- | --- | --- |
| Ollama | 11434 | native (`/api/tags`, `/api/ps`, `/api/generate`) |
| LM Studio | 1234 | OpenAI-compatible |
| llama.cpp server / LocalAI | 8080 | OpenAI-compatible |
| vLLM | 8000 | OpenAI-compatible |
| Jan | 1337 | OpenAI-compatible |
| text-generation-webui | 5000 | OpenAI-compatible |
| KoboldCpp | 5001 | OpenAI-compatible |

Anything on a custom port works via `--url`.

GPU info comes from `nvidia-smi` on NVIDIA machines, and from `sysctl` on Apple Silicon (unified memory total). It's skipped when you scan a remote host.

## How the benchmark works

- **Warm-up first.** One tiny request loads the model so run 1 doesn't include disk-to-VRAM time.
- **Streaming.** Time-to-first-token is measured from request start to the first streamed token.
- **tok/s** is decode speed. On Ollama it uses the server's own `eval_count` / `eval_duration`. On OpenAI-style servers it uses the reported `usage.completion_tokens` (falling back to counting stream chunks) over the time after the first token.
- `temperature` is `0` so runs are comparable.

## Development

```bash
python -m unittest discover -s tests -v
```

The tests spin up in-process fake Ollama and OpenAI-style servers, so no GPU or models are needed.

## Ideas / roadmap

- [ ] `--watch` mode with a live-updating dashboard
- [ ] AMD (`rocm-smi`) and Intel GPU support
- [ ] Compare mode: benchmark several models or servers side by side
- [ ] Open WebUI and ComfyUI detection
- [ ] Prompt-processing (prefill) speed for long contexts

PRs welcome.

## License

MIT
