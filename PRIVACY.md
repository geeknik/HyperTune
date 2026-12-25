# Privacy

HyperTune is a local command-line tool. It has no project-operated account, hosted dashboard, or application telemetry service. This document describes the current code; model providers, package indexes, and model download services have their own data practices.

## Data sent over the network

- To generate a response, HyperTune sends your prompt, selected model, and generation settings to the provider you choose: OpenAI, Anthropic, Google Gemini, or OpenRouter. It uses that provider's API key from an environment variable for authentication. OpenRouter may route a request to an underlying model provider; review the selected service's privacy and retention terms before sending sensitive material.
- The OpenRouter adapter also requests model capability metadata from OpenRouter. Its generation requests include the public HyperTune repository URL and application name in HTTP headers.
- Local scoring uses an `all-MiniLM-L6-v2` sentence embedding model. If the model is not already cached, the underlying library may download it. NLTK language resources are installed by the explicit setup command; runtime checks report missing resources rather than downloading them.

HyperTune does not intentionally send generated responses to a second scoring API. Its embedding and heuristic scoring run locally. Dependencies and external services may have behavior outside this project's control.

## Data kept on your computer

- During a run, prompts, responses, settings, and scores are held in process memory. The CLI prints the first 80 characters of the prompt, previews of the top responses (up to 500 characters each by default), and response-derived top terms. `--full` prints complete displayed responses. Terminal scrollback and captured command output may retain this information.
- `--output FILE` writes a JSON export with the complete prompt and generated responses, model and settings, scores, and a timestamp. On POSIX systems, a newly written export is created through an owner-only temporary file and atomically replaces the requested destination. Protect copies and backups too.
- Unless `--no-charts` is set, the CLI may write `hypertune_dashboard.png` and `hyperparameter_exploration.png` in the working directory when enough results are available. These charts contain score and parameter summaries rather than full response text. They are ordinary files subject to your filesystem permissions.
- The optional Python `Database` helper stores prompts, responses, settings, and scores in a local SQLite file (`hypertune.db` by default). The CLI does not use this helper automatically. SQLite content is not encrypted by HyperTune.
- Explicit benchmark runs can write raw generated responses and measurements to their chosen output directory. Published benchmark artifacts in this repository use synthetic prompts. Do not commit runs containing private data.

HyperTune does not encrypt or automatically delete exports, charts, SQLite files, or benchmark artifacts. To remove local copies, delete the files you created and check terminal logs, backups, and other copies. Provider-held data must be managed under that provider's own policy and account controls.

## Choices and precautions

Use non-sensitive prompts when possible. Omit `--output` to avoid a JSON export, use `--no-charts` to avoid chart files, and avoid the optional `Database` helper if persistent storage is unnecessary. Keep API keys out of prompts, source control, and shared command output. For a suspected exposure caused by HyperTune, use the private reporting channel in [SECURITY.md](SECURITY.md).
