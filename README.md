# DuplexChat

**AI that thinks while you type.**

DuplexChat is a speculative inference protocol that eliminates perceived latency in AI chat by generating responses *while the user is still typing*. By the time you press Enter, the answer is already streaming.

## How It Works

Traditional chat: `Type → Send → Wait → Response`
DuplexChat: `Type (AI starts early) → Send → Response already flowing`

```
Timeline comparison:

Normal:     [  user typing  ] → [TTFT wait] → [tokens streaming...]
DuplexChat: [  user typing  ]
                    ↑ speculation fires
                    [  tokens streaming...  ]
                              ↑ user hits Enter — response already visible
```

DuplexChat runs a 4-state FSM (IDLE → BUFFERING → SPECULATING → COMMITTED) that:

1. **Buffers** keystrokes as the user types
2. **Speculates** — fires an inference request after a debounce period and minimum word threshold
3. **Streams** the speculative response as a live preview below the input
4. **Promotes** the speculation to a committed response when the user presses Enter — if the prompt matches, the response is already there

## Benchmark

Same model, same prompts, same server:

| Metric | Normal | DuplexChat | Δ |
|--------|--------|------------|---|
| Avg Tok/s | 40.3 | 36.0 | ≈ |
| Avg TTFT | 0.544s | 0.731s | — |
| **Perceived Wait** | **0.544s** | **0.000s** | **-100%** |

DuplexChat completely absorbs the model's TTFT into the user's typing time.

## Quick Start

```bash
# Clone
git clone https://github.com/Achilles1089/duplex-chat.git
cd duplex-chat

# Install
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run (point to any OpenAI-compatible API)
python server.py --api http://localhost:8090/v1 --port 8765

# Open
open http://localhost:8765/index.html
```

## Usage

```bash
# Start with a local model (e.g., mlx_lm, llama.cpp, vLLM, Ollama)
python server.py --api http://localhost:8090/v1 --port 8765

# Or use OpenAI
python server.py --api https://api.openai.com/v1 --port 8765
```

Then open `http://localhost:8765/index.html` and start typing. The AI begins composing a response after 3 words and a 400ms debounce. Both parameters are adjustable in the UI sidebar.

## Benchmark

Run the built-in benchmark to compare Normal vs DuplexChat on your hardware:

```bash
python benchmark.py --api http://localhost:8090/v1 --rounds 3 --max-tokens 256
```

## Architecture

```
┌─────────────┐     WebSocket      ┌──────────────┐     HTTP/SSE     ┌─────────────┐
│  Browser UI │ ←──────────────→   │  server.py   │ ──────────────→  │  LLM API    │
│ index.html  │   typing events    │  (middleware) │   /chat/complete │ (any OpenAI  │
│             │   token streams    │  4-state FSM  │   streaming      │  compatible) │
└─────────────┘                    └──────────────┘                  └─────────────┘
```

- **`server.py`** — Python WebSocket middleware. Manages the FSM, debounce, cancel/restart logic, and streams tokens from any OpenAI-compatible API.
- **`index.html`** — Self-contained frontend. Dark theme, live preview panel, session stats, built-in benchmark.
- **`benchmark.py`** — Standalone comparison script. Simulates typing speed to measure perceived wait time.

## Configuration

Adjustable via the UI sidebar:

| Parameter | Default | Description |
|-----------|---------|-------------|
| Debounce | 400ms | Wait after last keystroke before firing speculation |
| Min Words | 3 | Minimum word count to trigger speculation |

## Requirements

- Python 3.10+
- Any OpenAI-compatible inference API (mlx_lm, llama.cpp server, vLLM, Ollama, OpenAI, etc.)

## License

MIT
