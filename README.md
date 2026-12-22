# local-ai-worker

Lets Claude Code hand off code reading to a language model running on my own Linux machine.

**Stack:** Python, MCP, Ollama, systemd, Linux with an AMD GPU · **Status:** personal project, local network only

## What it is

Two small programs. One runs on a Mac next to Claude Code, finds the relevant files and reads them. The other runs on a Linux machine with a GPU and passes the question to a local model.

## Why I built it

Reading a large code base uses up a lot of an AI assistant's context. I had a Linux machine with a 12 GB GPU, so I wanted to see if a local model could do the first pass.

## How it works

```text
Mac                              Linux machine
Claude Code
    │ MCP
mcp-server ──HTTP, port 8787──> worker ──localhost──> Ollama ──> model
```

- **Ollama stays private.** It listens on localhost only. The worker is the only way in.
- **The worker does one thing.** It takes text and returns text. It runs no commands and uses only the Python standard library.
- **Access is limited by IP address.** An empty or broken list means nobody gets in.
- **The repository is read-only.** Paths outside it are refused, including through symlinks.
- **Common secret files are never sent.** For example `.env`, private keys and Terraform state.
- **It can fall back.** If the Linux machine does not answer, a smaller model on the Mac can take over.
- **Logs hold no code.** They keep the start of the question, file names, sizes, times and errors.

I compared two models on this setup. Qwen 14B answered 10 of 10 questions on the first try, Devstral 24B only 5 of 10, and it was about 2.6 times slower. Details and limits are in [docs/benchmark.md](docs/benchmark.md).

## Run it

**On Linux**, with [Ollama](https://ollama.com/) installed:

```bash
ollama pull qwen2.5-coder:14b
cp worker/config.example.json worker/config.json   # set bind_host and allowed_clients
python3 worker/worker.py worker/config.json
```

To run it as a service, copy the repository to `/opt/local-ai-worker` and:

```bash
sudo useradd --system --no-create-home ai-worker
sudo cp worker/ai-worker.service.example /etc/systemd/system/ai-worker.service
sudo systemctl daemon-reload
sudo systemctl enable --now ai-worker
```

**On the Mac:**

```bash
python3 -m venv .venv
.venv/bin/pip install -r mcp-server/requirements.txt
cp mcp-server/config.example.json mcp-server/config.json   # set repo_root and worker_url
claude mcp add local-ai -- "$PWD/.venv/bin/python" "$PWD/mcp-server/server.py"
```

Use the same `num_ctx` in both config files. Ollama cuts off longer input without an error.

**Tests** need neither a GPU nor Ollama:

```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest mcp-server/tests
.venv/bin/python -m pytest worker/tests
```

## Status and limits

- The traffic is plain HTTP and the only access check is the IP address. Do not open the port to the internet.
- There is no request queue, so several questions at once compete for the same GPU.
- File search is a simple keyword search. It gets slow on very large repositories.
- The secret-file check goes by file name. It will not find a password written inside normal code.
- The model can be wrong, so its answer is only a first draft.
- I built this with the help of an AI coding assistant.

## What I learned

- Running a local model on an AMD GPU, and what happens when it does not fit in memory
- Keeping a service small and closed by default
- Why a timeout while waiting for an answer needs different handling than a refused connection
