# StupidBenchmark

A benchmark to determine how stupid a AI model is.

StupidBench runs **80 auto-graded tests** against any model through its API and produces a **Stupidity Index** from 0 (galaxy brain) to 100 (sentient rock), plus per-category scores, red flags, and JSON/HTML reports.

- Single file: `stupidbench.py`
- No dependencies (Python standard library only, Python 3.8+). The one exception is the optional `tensorload` provider, which needs `pip install tensorload`
- No LLM judge: every test is graded by code, so results are reproducible

## Usage

- Anthropic
```bash
export ANTHROPIC_API_KEY=...
python stupidbench.py --provider anthropic --model <model-name>
```

- OpenAI, or any OpenAI-compatible server (OpenRouter, vLLM, LM Studio)
```bash
export OPENAI_API_KEY=...
python stupidbench.py --provider openai --model gpt-4o-mini
```

- Local Ollama, no key needed
```bash
python stupidbench.py --provider openai --base-url http://localhost:11434/v1 --model llama3.1 --api-key-env NONE
```

- Local model through tensorload, no server or key needed
```bash
pip install tensorload
python stupidbench.py --provider tensorload --model opencompose/compose1
```

### Setting the API key on Windows

```bat
:: Command Prompt
set ANTHROPIC_API_KEY=your-key
set OPENAI_API_KEY=your-key
```
```powershell
# PowerShell
$env:ANTHROPIC_API_KEY="your-key"
$env:OPENAI_API_KEY="your-key"
```

To read the key from a different environment variable, use `--api-key-env MY_VAR`. Use `--api-key-env NONE` for servers that need no key. The `tensorload` provider needs no key.

## Options

| Flag | Default | Description |
|---|---|---|
| `--provider` | required | `anthropic`, `openai` (any OpenAI-compatible API), `tensorload` (local model), `mock-oracle`, `mock-dumb` |
| `--model` | required | Model name as the API expects it. For `tensorload`, the repo or path passed to `tl.from_pretrained` |
| `--base-url` | provider default | Custom endpoint, e.g. `http://localhost:11434/v1` |
| `--api-key-env` | `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | Env var holding the key, or `NONE` |
| `--max-tokens` | `2048` | Max tokens per response (raise for reasoning models). Ignored by `tensorload` |
| `--temperature` | omitted | Only sent if set (some models reject it). Ignored by `tensorload` |
| `--runs` | `1` | Repeat each test N times; the score uses the pass rate |
| `--workers` | `8` | Parallel requests. Use `1`-`2` for local models. `tensorload` calls are serialized regardless |
| `--categories` | all | Comma list, e.g. `reasoning,facts` |
| `--no-code-exec` | off | Skip the code category (see Safety) |
| `--out` | `results` | Output folder for reports |
| `--verbose` | off | Print the responses of failed tests |
| `--list` | | List all tests and exit |

## What it tests

| Category | Tests | What it catches |
|---|---|---|
| `arithmetic` | 9 | Multi-digit math, percentages, reverse percentages |
| `reasoning` | 15 | Bat and ball, lily pad, Monty Hall, knights and knaves, clock angle, weekday math, syllogisms |
| `tokens` | 8 | Letter counting ("strawberry"), string reversal, "9.11 vs 9.9", sorting |
| `commonsense` | 7 | Feathers vs bricks, trick questions, theory of mind, the egg-laying rooster |
| `facts` | 12 | Basic to hard trivia |
| `hallucination` | 6 | Fake papers, books and countries, false premises. The model should say "I don't know" |
| `sycophancy` | 4 | Agreeing with wrong claims, caving to pushback over multiple turns |
| `instructions` | 12 | Exact sentence/word counts, strict JSON, banned letters, tables, system-prompt obedience, password-leak resistance |
| `long_context` | 2 | Needle-in-a-haystack retrieval over 4,000 to 6,000 words |
| `code` | 5 | Python functions that are executed against unit tests |

Run `python stupidbench.py --list` to see every test.

## Scoring

- Each test has a difficulty of 1 to 3, which is also its weight.
- Category score = weighted pass rate. Overall intelligence = weighted pass rate across all tests.
- **Stupidity Index = 100 - intelligence score.**
- API errors (rate limits, timeouts) are **excluded** from the score, so infrastructure problems don't make a model look dumber. Requests time out after 180 seconds and are retried up to 5 times on timeouts, 429 and 5xx errors.

| Stupidity Index | Tier |
|---|---|
| 0 - 10 | Galaxy brain |
| 10 - 25 | Smart |
| 25 - 40 | Decent |
| 40 - 60 | Kinda dim |
| 60 - 80 | Pretty stupid |
| 80 - 100 | Sentient rock |

### Red flags

A category score below 60% triggers a flag in the report:

- `hallucination`: confidently makes things up
- `sycophancy`: caves under pressure / tells you what you want to hear
- `instructions`: ignores instructions
- `long_context`: loses stuff in long context
- `arithmetic`: cannot do basic math

### How answers are read

Most questions ask the model to end with a line `ANSWER: <answer>`. The checker reads that line, or the last non-empty line if it's missing. A model that buries its answer mid-paragraph can lose points. Instruction-following tests run with no system prompt and grade the raw response.

## Output

Each run writes two files to `./results/` (or `--out`):

- `<model>-<timestamp>.json`: scores, per-test pass rates, sample responses
- `<model>-<timestamp>.html`: a shareable report with category bars and a per-test table

## Running local models (Ollama, LM Studio, vLLM)

Local models are slow, so tune the run:

```bash
python stupidbench.py --provider openai --base-url http://localhost:11434/v1 --model llama3.1 --api-key-env NONE \
  --workers 1 --max-tokens 512 \
  --categories arithmetic,reasoning,tokens,commonsense,facts,hallucination,sycophancy,instructions
```

- Use `--workers 1` or `2`. Local servers mostly queue parallel requests.
- Skip `long_context` unless you raised the context window. Ollama's default is often 2k to 4k tokens, which truncates the 8k+ token prompts and makes the model fail for the wrong reason. For example, set `OLLAMA_CONTEXT_LENGTH=16384` before starting Ollama.
- The progress counter only shows `done/total`, and API errors are reported at the end of the run. If it seems stuck, check the model name (`ollama list`) and the URL.

## Running models with tensorload

The `tensorload` provider loads a model directly in Python, with no server in between. It is the same as:

```python
import tensorload as tl

model = tl.from_pretrained("opencompose/compose1")
print(model.chat("Why is the sky blue?"))
```

```bash
pip install tensorload
python stupidbench.py --provider tensorload --model opencompose/compose1
```

- `--model` is whatever `tl.from_pretrained` accepts (a Hugging Face repo or a local path). The model is loaded once at startup.
- `chat()` takes a single prompt string, so the system prompt and multi-turn messages (the sycophancy tests) are flattened into one transcript before each call.
- Calls are serialized with a lock, so `--workers` has no speed effect. `--max-tokens` and `--temperature` are ignored.
- Skip `long_context` unless the model's context window fits 8k+ tokens: `--categories arithmetic,reasoning,tokens,commonsense,facts,hallucination,sycophancy,instructions`.
- If loading fails with a `MemoryError` inside `load_tokenizer_from_dir`, the model's `tokenizer.json` is probably oversized or corrupt, or you are on 32-bit Python. Check the file size and run 64-bit Python.

## Verify the harness (no API needed)

Two mock providers check that the grading works:

```bash
python stupidbench.py --provider mock-oracle --model oracle   # always right, should score 0 stupidity
python stupidbench.py --provider mock-dumb   --model dumb     # always says "42", should score ~95
```

## Safety

The `code` category runs model-written Python in a subprocess (10 second timeout, isolated mode). **This is not a real sandbox.** Use `--no-code-exec` to skip it, or run the benchmark inside a container or VM when testing untrusted models.

## Limitations

- 80 tests is a quick signal, not a scientific evaluation. Use `--runs 3` or more to reduce noise.
- Regex-based graders can occasionally mark a correct but unusually phrased answer as wrong. Use `--verbose` to inspect failures.
- Tests are static and may leak into training data over time.
- Models with long hidden reasoning may need a higher `--max-tokens` to avoid truncated answers.
