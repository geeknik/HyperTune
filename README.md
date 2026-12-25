# HyperTune

HyperTune samples generation settings for a selected LLM provider, scores the responses with local heuristics, and shows the results in the terminal and optional PNG charts. It is an exploration tool: a high score is not proof that an answer is correct or that the sampled settings are optimal.

See [PRIVACY.md](PRIVACY.md) for what is sent to providers and what HyperTune stores locally.

## Features

- **Multi-Provider Support**: Works with OpenAI, Anthropic Claude, Google Gemini, and OpenRouter
- **Semantic Scoring**: Uses sentence embeddings to estimate coherence and prompt relevance
- **Quality Detection**: Penalizes some repetitive or degenerate outputs
- **JSON Export**: Saves full responses and run metadata for further analysis
- **PNG Charts**: Plots scores and sampled parameters when enough results are available
- **Flexible Output**: Control verbosity with truncation and top-N display options

## Supported Providers

The built-in adapters are OpenAI, Anthropic, Google Gemini, and OpenRouter. Run `hypertune --list-providers` to see their configured default and example model IDs. This list is local metadata; model availability and accepted settings depend on your provider account and can change.

The current Anthropic adapter varies `max_tokens` only because its current API version does not accept `temperature` or `top_p` ([Anthropic Messages API](https://platform.claude.com/docs/en/build-with-claude/working-with-messages)). Direct provider calls reject unknown or out-of-range settings before making a request.

The OpenAI default is `gpt-6-luna`, OpenAI's listed replacement for `gpt-4.1` and a lower-cost choice for repeated tuning runs ([API deprecations](https://developers.openai.com/api/docs/deprecations), [Luna model page](https://developers.openai.com/api/docs/models/gpt-6-luna)). The adapter requests `reasoning_effort: none` for Luna and `gpt-5.6-sol`, so it can vary `temperature` and `top_p` on those models. For `gpt-6-astra` and other reasoning-capable GPT-5/6 models, it varies only the completion-token limit; sampling controls are rejected locally. The adapter sends `max_completion_tokens` to these modern models and keeps the legacy request format for older models ([Sol model page](https://developers.openai.com/api/docs/models/gpt-5.6-sol), [Astra model page](https://developers.openai.com/api/docs/models/gpt-6-astra), [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)). Model access depends on your OpenAI account. The OpenAI request behavior has unit coverage, but has not been exercised against the live API in this repository.

For OpenRouter, each generation run fetches the selected model's advertised `supported_parameters` once, varies only those settings, and requires the routed endpoint to honor every supplied setting ([Models API](https://openrouter.ai/docs/api_reference/models), [provider routing](https://openrouter.ai/docs/guides/routing/provider-selection)). The request fails if model metadata is unavailable; `max_tokens` is required and defaults to 1024 for direct adapter calls. An endpoint may still reject a value within the adapter's generic range; that sample fails without changing its recorded settings. Model IDs ending in `:batch` require OpenRouter's separate Batch API and are rejected by this synchronous adapter ([Batch API](https://openrouter.ai/blog/announcements/batch-api/)).

As checked on 2026-12-24, `mistralai/mistral-5-nano` advertises `top_p` and repetition penalties but rejects nondefault values while its mandatory reasoning mode is active. HyperTune therefore varies only `max_tokens` for that model. Reasoning models can spend a small output budget entirely on reasoning and return no text; use enough `max_tokens` for the intended prompt ([OpenRouter error guide](https://www.openrouter.ai/docs/api_reference/errors-and-debugging)).

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/geeknik/hypertune
   cd hypertune
   python3.12 -m venv .venv && source .venv/bin/activate
   ```

2. Install HyperTune and its declared dependencies:
   ```bash
   python -m pip install -e .
   python -m nltk.downloader punkt punkt_tab stopwords
   ```

3. Set the API key for the provider you will use:
   ```bash
   export OPENAI_API_KEY='your-openai-api-key-here'
   ```

   For other providers, use `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, or `OPENROUTER_API_KEY`. The first scoring run may download the embedding model. Missing NLTK data causes an error with the install command.

## Testing

Run the repository test suite in a local virtual environment:

```bash
make setup
make test
```

## Usage

### Basic Usage

```bash
hypertune --prompt "Your prompt here" --iterations 10
```

### CLI Options

| Option | Description |
|--------|-------------|
| `--prompt` | Input prompt for generation (required) |
| `--iterations` | Number of attempts, 1–1,000 (default: 5) |
| `--provider` | LLM provider: openai, anthropic, gemini, openrouter (default: openai) |
| `--model` | Specific model to use (uses provider default if not specified) |
| `--output FILE` | Save full results to JSON file |
| `--top N` | Positive number of top results to display (default: 3) |
| `--full` | Show full response text (default: truncated to 500 chars) |
| `--no-charts` | Disable chart generation |
| `--list-providers` | List available providers and models |

### Examples

```bash
# Basic run with OpenAI
hypertune --prompt "Explain quantum computing" --iterations 10

# Use Anthropic and save results
hypertune --prompt "Write a poem" --provider anthropic --output results.json

# Inspect configured providers without making a generation request
hypertune --list-providers

# Quick run without charts
hypertune --prompt "Hello world" --iterations 3 --no-charts
```

## Output

### Terminal Output

The CLI displays:
- Score breakdown for top responses (coherence, relevance, complexity, quality penalty)
- Hyperparameters used for each response
- Response text (truncated by default, use `--full` for complete text)
- Score statistics (best, worst, mean, std)
- Best performing hyperparameters

### JSON Export

Use `--output results.json` to save a JSON document like this (one result shown):
```json
{
  "metadata": {
    "timestamp": "2026-12-24T09:00:00",
    "prompt": "Your prompt",
    "provider": "openai",
    "model": "selected-default-model-id",
    "iterations": 1
  },
  "results": [
    {
      "text": "Generated response.",
      "total_score": 0.7,
      "coherence_score": 0.7,
      "relevance_score": 0.7,
      "complexity_score": 0.7,
      "quality_penalty": 1.0,
      "hyperparameters": {"temperature": 0.5, "top_p": 0.9}
    }
  ],
  "summary": {
    "best_score": 0.7,
    "best_hyperparameters": {"temperature": 0.5, "top_p": 0.9},
    "scores_distribution": {"min": 0.7, "max": 0.7, "mean": 0.7}
  }
}
```

Exports contain the prompt and complete generated text. On POSIX systems, new export files are written with owner-only permissions and replace the destination after a complete write. Keep them out of source control; see [SECURITY.md](SECURITY.md).

### Visualizations

Two charts are generated (disable with `--no-charts`):

**`hypertune_dashboard.png`** - Analysis dashboard with:
- Score distribution histogram
- Stacked score breakdown showing coherence/relevance/complexity contributions
- Parameter correlation heatmap
- Temperature vs score trend line when temperature varies
- Best vs worst response comparison

<img width="900" alt="Example HyperTune dashboard with score distribution, score components, parameter correlations, and response comparisons" src="https://github.com/user-attachments/assets/7fbd50b2-90e4-4403-b40d-4b99e8ab42cf" />

**`hyperparameter_exploration.png`** - Detailed parameter analysis:
- Scatter plots with trend lines and correlation coefficients when a parameter varies
- Box plots showing score variance by parameter range

<img width="900" alt="Example hyperparameter exploration chart with score scatter plots and box plots" src="https://github.com/user-attachments/assets/569a776c-244b-44b7-ba4e-79421fd8724b" />


## How It Works

1. **Generation**: Responses are generated with random hyperparameter combinations within the adapter's declared ranges. The prompt is limited to 10,000 characters, attempts to 1–1,000, and accepted responses to 100,000 characters. Each attempt may incur provider charges.

2. **Scoring**: Each response is scored on three dimensions using sentence embeddings (all-MiniLM-L6-v2):
   - **Coherence (40%)**: Semantic similarity between consecutive sentences
   - **Relevance (40%)**: Semantic similarity between response and prompt
   - **Complexity (20%)**: Vocabulary diversity, word length, sentence structure

3. **Quality Filtering**: Degenerate responses (repetitive characters, word spam, low diversity) receive a quality penalty that reduces their total score.

4. **Analysis**: Results are sorted by score to compare the sampled combinations. Scores are heuristic and do not measure factual accuracy, safety, or statistical significance. Random sampling and provider variability mean repeated runs can rank settings differently.

```mermaid
flowchart LR
    P[Prompt and sampled settings] --> G[Provider response]
    G --> C[Coherence 40%]
    G --> R[Relevance 40%]
    G --> X[Complexity 20%]
    C --> W[Weighted score]
    R --> W
    X --> W
    G --> Q[Quality penalty]
    W --> T[Multiply by penalty]
    Q --> T
    T --> A[Rank responses]
```

The optional Python `Database` helper stores results in SQLite. Its `get_best_params(prompt)` method returns the highest-scoring stored temperature and `top_p` for that exact prompt (newest row wins a tie), or `None` if there is no match. It does not search for semantically similar prompts.

## Performance evidence

The offline [benchmark script](benchmarks/scoring_kernels.py) compares the prior pairwise cosine loops with the current vector calculations at four input sizes per kernel. Reproduce the figures and [per-run timings](docs/benchmarks/scoring-kernels.csv) with `.venv/bin/python benchmarks/scoring_kernels.py --output-dir docs/benchmarks`. It uses fixed-seed synthetic embeddings, including a zero vector, takes the median of five timed calls per implementation and size, and checks output agreement within `1e-10`.

![Two before-and-after bar charts comparing prior pairwise loops with current vector calculations at 256 and 64 embeddings. The vertical axis is logarithmic.](docs/benchmarks/scoring-before-after.png)

![Two line charts showing median kernel time across four embedding counts for adjacent coherence and all-pairs similarity. The vertical axis is logarithmic.](docs/benchmarks/scoring-scaling.png)

The figures and table come from the same run on macOS arm64 with Python 3.12.9, NumPy 2.5.5, and scikit-learn 1.10.0. Both charts use logarithmic time axes.

| Scoring kernel | Input | Prior median | Current median | Speedup | Absolute output difference |
|---|---:|---:|---:|---:|---:|
| Adjacent coherence | 256 × 384 embeddings | 29.249 ms | 0.100 ms | 292.1× | 1.11e-16 |
| All-pairs similarity | 64 × 384 embeddings | 222.938 ms | 0.050 ms | 4,462.4× | 1.11e-16 |

These measurements exclude embedding inference, model downloads, and provider network calls. They show the effect on the scoring kernels, not end-to-end generation time.

## Bounded OpenRouter pilot

On 2026-12-25, a [frozen 54-request pilot](experiments/model-eval-20261225-b.json) sampled three models on three fixed arithmetic prompts, two temperatures (0.3 and 0.8), and three repeats per setting. Every request returned text. The run took 73.9 seconds and OpenRouter reported $0.00642474 in total usage cost. The [raw responses and request measurements](docs/benchmarks/model-eval-20261225-b/rows.json) and [run status](docs/benchmarks/model-eval-20261225-b/status.json) are archived.

![Four-panel pilot chart showing the spread of individual heuristic scores, exact numeric answer rate, median request latency, and provider-reported cost for three OpenRouter models at two temperatures.](docs/benchmarks/model-eval-20261225-b-replay1/corrected-evaluation.png)

| Model | Responses | Correct final answer | Mean heuristic score ± SD | Median latency | Reported cost |
|---|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 18 | 18 | 0.6790 ± 0.0719 | 1.437 s | $0.00098440 |
| Muse Glimmer 1.5 | 18 | 18 | 0.7330 ± 0.0584 | 0.575 s | $0.00498356 |
| Solar Mini 4.5 | 18 | 18 | 0.7524 ± 0.0731 | 1.171 s | $0.00045678 |

The first answer parser marked seven correct responses as wrong because their final number had a period. A separate, [frozen replay](experiments/model-label-replay-20261225-b1.json) corrected those labels from the archived response text, produced the chart above, and made zero new API requests. The [corrected labels and summary](docs/benchmarks/model-eval-20261225-b-replay1/summary.json) preserve the original rows and chart for audit. From a checkout of the [archived evidence commit](https://github.com/geeknik/HyperTune/tree/f28bf76), with the manifest's Python and dependency versions installed, check both artifact sets without spending credits:

```bash
.venv/bin/python experiments/model_evaluation.py verify experiments/model-eval-20261225-b.json
.venv/bin/python -m experiments.replay_model_labels verify experiments/model-label-replay-20261225-b1.json
```

These were three easy arithmetic prompts, so 54/54 exact final answers do not establish broader model accuracy or a quality winner. The heuristic score spread also shows why a single high score is weak evidence. Costs are provider-reported usage for this run; latency depends on routing and load. The pilot used a $0.01 local spend stop that can overshoot by one request. A provider-side key limit is needed for a hard cap.

An earlier 128-token attempt stopped after 22 requests and is excluded from this comparison. Cost was unavailable for 16 of those requests, so the pilot's reported cost is not total project spend.

## New objective task screen

A second [frozen manifest](experiments/model-eval-20261225-c.json) used five new tasks: multi-step arithmetic, inventory, driving time, approved transaction net, and a directed shortest path. Each of the same three models received two requests per task at each of two temperatures, for 60 planned requests. The [raw rows](docs/benchmarks/model-eval-20261225-c/rows.json) and [hashed status](docs/benchmarks/model-eval-20261225-c/status.json) record all attempts. The run completed in 79.3 seconds with $0.00864846 in provider-reported cost, below its $0.01 local stop.

![Four-panel chart of individual heuristic scores, correct final answer fraction, median successful request latency, and total provider-reported cost for three models at two temperatures on five new tasks.](docs/benchmarks/model-eval-20261225-c/evaluation.png)

| Model | Attempts | Correct final answer | Mean heuristic score ± SD | Median successful latency | Reported cost |
|---|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 20 | 20 | 0.7084 ± 0.0502 | 1.477 s | $0.00137730 |
| Muse Glimmer 1.5 | 20 | 20 | 0.6617 ± 0.0618 | 0.623 s | $0.00672648 |
| Solar Mini 4.5 | 20 | 19 | 0.7069 ± 0.0626 | 1.313 s | $0.00054468 |

All 59 visible final numeric answers matched their independently calculated references. One Solar Mini request exhausted its 512-token limit with empty visible text; it is counted as an unsuccessful attempt and its reported cost is included. Scores and latency above use successful responses; costs include all metered attempts. Check the frozen artifact hashes and counts without making API requests:

```bash
.venv/bin/python experiments/model_evaluation.py verify experiments/model-eval-20261225-c.json
```

These tasks were written after the first pilot and frozen before this run, but were not sampled from a representative or blinded benchmark. The small set and two repeats per setting do not support a general quality ranking or a default-model change.

## Verification

On the same Python 3.12 environment, both `.venv/bin/pytest -q` and `make test` passed 183 tests with 95.04% package coverage. The regression tests cover invalid provider inputs, empty responses and usage metering, final numeric answer parsing, model metadata failures and parameter filtering, reasoning-aware OpenAI request fields, keyless provider listing, constant-parameter charts, database selection and input validation, JSON export replacement and permissions, and the pilot's frozen-response label replay. A separate smoke check loaded the real embedding model and encoded two sentences into a 2 × 384 array. The CI workflow runs pytest with the 80% coverage gate and pylint on Python 3.10, 3.11, and 3.12 for pushes and pull requests.

On 2026-12-24, direct adapter smoke requests with the synthetic prompt “Reply with exactly OK.” returned text from seven of the requested synchronous OpenRouter models: `tencent/hy4.1-flash`, `mistralai/mistral-5-nano`, `deepseek/deepseek-v4.1-flash-1214`, `recursive/flint-v1.1:free`, `meta/muse-glimmer-1.5`, `meta/muse-ember-1.1`, and `upstage/solar-mini-4-5`. The first six used a 128-token cap; Solar Mini also returned text with an 8-token cap. `prime-intellect/intellect-4:free` and `liquid/lfm-3-1.7b:free` returned HTTP 404 because this account's privacy settings exclude their free endpoints. The `qwen/qwen4-35b-a3b:batch` ID was not submitted to the synchronous API. An end-to-end one-iteration CLI run with Solar Mini produced one valid response and a local score; one sample does not establish answer quality or tuning effectiveness.

The built wheel was also installed into a separate virtual environment and its `hypertune --help` command ran from outside the repository. This checks that the console entry point and its module are present in the distribution.

## Contributing

Contributions are welcome through pull requests. For security reports, use the private channel in [SECURITY.md](SECURITY.md); there is no bug bounty.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Disclaimer

This tool interacts with various LLM provider APIs. The authors are not responsible for any misuse or for any offensive content that may be generated.
