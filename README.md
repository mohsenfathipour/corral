<p align="center">
  <img src="docs/logo.svg" width="72" height="72" alt="Corral logo">
</p>

<h1 align="center">Corral</h1>

<p align="center">
  <b>The self-hosted control panel for your Ollama server.</b><br>
  Find, download, load and test local LLMs, and watch your GPU, from one web page.
</p>

<p align="center">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-6366f1"></a>
  <img alt="Python 3.6+" src="https://img.shields.io/badge/python-3.6%2B-3776ab">
  <img alt="No dependencies" src="https://img.shields.io/badge/dependencies-none-22c55e">
  <a href="https://corral.mohsenfathipour.com/"><img alt="Website" src="https://img.shields.io/badge/website-corral-0ea5e9"></a>
</p>

![Corral models page: every installed Ollama model with size, quantization and capabilities, and live VRAM, GPU, CPU, RAM and disk usage in the top bar](docs/screenshots/models.png)

Corral is a web UI for running an [Ollama](https://ollama.com) server, the way LM Studio works on a desktop. Run it on the machine that hosts Ollama and open it in a browser from anywhere on your network. It is one Python file and one HTML file, with no packages to install and no build step. It has a light and a dark theme; by default it follows your system setting, and the button at the top right switches it.

Corral is for the person who looks after the server. If you want a chat app for end users, use a chat front end; Corral is where you decide which models that app can use.

## What you can do

### Find and download models

Search the Ollama library or GGUF models on Hugging Face, then sort and filter the results. Each model has its own page that lists every version with an estimate of whether it fits on this server's GPU at the context length you choose. Corral suggests the best version for your GPU, says which loaded model it would unload, and checks free disk space before a download. Downloads run on the server in a queue, so they keep going after you close the browser. You can cancel a download, retry it, and it resumes from where it stopped.

![Discover page: searching the Ollama library for gemma3 and choosing a version to download](docs/screenshots/discover.png)

### Manage installed models

One table lists every model with its parameters, quantization, size on disk and capabilities (vision, tools, thinking, embedding). Filter and sort it, load a model into memory with the context length and keep-alive time you choose, eject it, or delete it.

### Watch the server live

The top bar and the Server page show VRAM, GPU use and temperature, CPU, RAM and disk, refreshed every 2 seconds. Below them are the loaded models, every request made through Corral with its tokens per second, and the Ollama log from `journalctl`, with polling noise hidden and repeated lines grouped.

![Server page: VRAM, GPU, CPU, memory and disk cards, loaded models, request history and the live Ollama log](docs/screenshots/server.png)

### Connect your apps

Each model has an API page with the base URLs, the model name, and documentation for the OpenAI-compatible and native Ollama endpoints. Examples come in curl, Python (requests and the OpenAI SDK), JavaScript and PHP, and **Try it** sends a real request from the page. **API doc for AI agents** downloads the same reference as one Markdown file, written for that model, to give to an AI agent or paste into a prompt.

![API page for qwen3:4b: base URLs, endpoint list, OpenAI chat completions reference and a Try it button](docs/screenshots/api.png)

### Test a model

The Chat tab streams replies and shows tokens per second, time to first token and load time. You can attach images, PDFs and text files: a vision model gets each PDF page as an image, and other models get the PDF's text. It supports thinking output for reasoning models, and a system prompt and sampling settings. OCR models such as DeepSeek-OCR, which have no chat template, get single-turn prompts and ready-made OCR instructions. If a reply starts repeating itself, Corral stops it.

## Install

You need Linux, Python 3.6 or newer, and Ollama running as a systemd service. GPU stats need `nvidia-smi`; without it Corral shows CPU and RAM only.

```bash
git clone https://github.com/mohsenfathipour/corral.git
cd corral
cp .env.example .env
nano .env            # set PANEL_PASSWORD
chmod 600 .env
python3 panel.py
```

Open `http://<server>:8070` and sign in as `admin` with the password you set.

### Run it as a service

```bash
sudo useradd --system --home /opt/corral corral
sudo cp -r . /opt/corral && sudo chown -R corral:corral /opt/corral
sudo cp /opt/corral/corral.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now corral
```

The service user needs to read the Ollama journal for the Logs tab; `corral.service` adds it to the `systemd-journal` group. To run as an existing user instead, change `User`, `Group` and the paths in `corral.service`.

## Configuration

Corral reads these from the environment or from `.env` next to `panel.py`.

| Variable | Default | Meaning |
|---|---|---|
| `PANEL_PASSWORD` | empty | Login password. Empty means no login, and Corral prints a warning. |
| `PANEL_USER` | `admin` | Login user name |
| `PANEL_HOST` | `0.0.0.0` | Address to listen on |
| `PANEL_PORT` | `8070` | Port to listen on |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama API address |
| `OLLAMA_SERVICE` | `ollama` | systemd unit whose journal the Logs tab shows |

## Security

Corral protects its own pages with HTTP Basic auth. It does not protect Ollama itself: if Ollama listens on `0.0.0.0:11434`, anyone who can reach that port can use and delete models without a password. Keep port 11434 behind a firewall or VPN, and put Corral behind HTTPS (for example a reverse proxy) if you open it beyond your LAN.

## FAQ

**Is Corral a replacement for Ollama?**
No. Corral talks to Ollama's API. Install Ollama first.

**Does it work on macOS or Windows?**
The model pages, downloads, API docs and chat work anywhere Python and Ollama run. The CPU, RAM and log views read `/proc` and `journalctl`, so they need Linux.

**Can I use Hugging Face models?**
Yes. Corral lists the GGUF files in a repository by quantization and pulls them with Ollama's `hf.co/<repo>:<quant>` support. Models split into several files cannot be pulled this way, and Corral marks them.

**Where are my chats stored?**
In your browser's local storage. The server keeps a request log (`requests.jsonl`) with the model, endpoint, client address, timings and token counts. It does not store message text.

## Contributing

Issues and pull requests are welcome. The whole app is `panel.py` (server, standard library only, Python 3.6 compatible) and `index.html` (plain JavaScript, no framework). Run `python3 panel.py` and reload the page to see a change.

## License

[MIT](LICENSE)
