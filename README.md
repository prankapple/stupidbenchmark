# StupidBenchmark
A benchmark to determine how stupid a AI model is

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
