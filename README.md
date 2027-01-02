# Aj-autonomousAgent

AJ is a personal AI assistant that runs on your Mac. Ask it questions, have it control apps and settings, or give it coding tasks. You can type or say "Hey AJ".

It uses free cloud models through [OpenRouter](https://openrouter.ai), and switches to a local model through [Ollama](https://ollama.com) when the cloud is unavailable or you've reached the free limit.

## What it can do

- **Chat** about code, research and general questions, with memory of past conversations.
- **Control your Mac:** open apps and websites, change the volume, set reminders and more. It says what it's about to do and waits for your "yes".
- **Work on code:** read, search and edit files, and run commands in a Docker sandbox.
- **Understand your project** using a map of the repository and search over its code.
- **Read files you upload**, including PDF, Word, Excel and images.
- **Listen and speak.** Speech recognition runs on your Mac.

## What you need

- macOS (developed on Apple silicon)
- Python 3.9 or later
- Node.js 20.9 or later
- [Ollama](https://ollama.com), for the local model and memory search
- An [OpenRouter API key](https://openrouter.ai/keys) (optional; without one, AJ uses only the local model)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (optional; needed for AJ to run commands)

The local model uses about 6 GB of memory while loaded.

## Setup

**1. Get the code**

```bash
git clone https://github.com/Hariharanaj/Aj-autonomousAgent.git
cd Aj-autonomousAgent
```

**2. Install the backend**

```bash
cd assistant_scaffold
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev,voice]"
cp .env.example .env
```

To use the cloud models, open `.env` and set `OPENROUTER_API_KEY`. Never commit this file.

**3. Install the interface**

```bash
cd ../aj-ui
npm ci
```

**4. Download the local models**

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

## Run it

From the `assistant_scaffold` folder:

```bash
.venv/bin/aj-ui
```

Open <http://localhost:3000>. The first start takes longer because it builds the interface. Press Ctrl+C to stop.

### Voice

Click the microphone in the chat box and speak. AJ sends your request when you pause, then reads its reply aloud. Your browser asks for microphone access the first time, and AJ downloads a small speech model.

To use "Hey AJ" instead of clicking, keep AJ running and open a second terminal in `assistant_scaffold`:

```bash
AJ_LOW_POWER=false .venv/bin/python -m aj_assistant.voice.pipeline
```

Allow microphone access if macOS asks, say "Hey AJ", wait for "Yes?", then speak.

### Desktop app

With AJ running and [Rust](https://rustup.rs) installed, run this from `aj-ui`:

```bash
npm run desktop:build
```

Press Cmd+/ to show or hide the app's window.

## Things to try

- "What time is it?"
- "Set volume to 40"
- "Open Safari and go to GitHub"
- "Write a function to reverse a string"
- "How does this project work?"

## Safety and privacy

- **AJ asks first.** Only four lookups run without your "yes": the time, the weather, web searches and listing open apps. This is fixed in the code, not decided by the AI model.
- **One "yes" covers a whole coding task.** AJ then edits files and runs commands without asking about each step.
- **Commands run in Docker.** If Docker isn't running, they fail instead of running directly on your Mac.
- **File tools are not sandboxed.** They work directly on your Mac's files, including `.env` files, so use version control and review the changes.
- **Cloud messages leave your Mac.** Don't send confidential information to the free models.
- **AJ is for one person on one computer.** It listens only on your Mac. Don't expose it to the internet.

## How it's organized

| Folder | Contents |
|---|---|
| `assistant_scaffold/` | Python backend: FastAPI server, agent, memory, search and voice |
| `assistant_scaffold/configs/` | Model and app settings |
| `assistant_scaffold/tests/` | Backend tests |
| `aj-ui/` | Next.js interface and Tauri desktop app |

The [backend README](assistant_scaffold/README.md) and [architecture notes](assistant_scaffold/docs/ARCHITECTURE.md) go into more detail.

## Tests

From `assistant_scaffold`:

```bash
make test
make lint
```

## Known limits

- The first reply from the local model can take a minute or more while it loads.
- The free "deep" cloud model set in `.env.example` is often offline, and those requests then use the slower local model. Set `OPENROUTER_DEEP_MODEL` in `.env` to choose another.
