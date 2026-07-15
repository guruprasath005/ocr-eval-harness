# OCR Evaluation Harness

Evaluate any vision model's OCR against ground truth — page by page — and record
**everything** in a single SQLite database.

Built for the case-sheet task: a case sheet has N page images, and each page has a
ground-truth `.txt`. You point the tool at your model's endpoint, run OCR on each
page, and get CER / WER / accuracy + a visual word-diff, all stored for comparison
across models.

## Run it (Windows / macOS / Linux)

You only need **Python 3** installed. Then:

- **macOS / Linux:** `./run.sh`
- **Windows:** double-click `run.bat` (or run it in a terminal)
- **Any OS:** `python setup.py`

That one command creates an isolated `.venv`, installs dependencies, launches the
server, and opens `http://127.0.0.1:5050` in your browser.

Options: `python setup.py --setup-only` (install only) · `python setup.py --run`
(skip install, just launch).

## Workflow

1. **Create a document** (e.g. "Case Sheet 1") in the sidebar.
2. **Add pages**: for each page enter the page number, pick the **image**, and the
   **ground-truth `.txt`** for that page. (7 pages → do this 7 times.)
3. **Select a page**, fill in your model's **endpoint + model name** (top of the
   page — remembered in the browser for next time), and click **Run OCR**.
4. See **metrics + word diff**; every run is saved to the run history and the
   model leaderboard.

## Endpoint types

- **openai** — OpenAI-compatible vision chat. `endpoint` = full URL to
  `.../v1/chat/completions` (llama.cpp server, vLLM, LM Studio, Ollama's `/v1`).
- **ollama** — native Ollama. `endpoint` = `http://localhost:11434/api/generate`,
  `model` = e.g. `gemma3n:e4b`.

## What's recorded (SQLite: `ocr_eval.db`)

- `documents` — each case sheet
- `pages` — page number, image file, ground-truth text
- `ocr_runs` — **every** run: api type, endpoint, model, prompt, raw OCR text,
  latency, CER, WER, char/word accuracy, edit distances, reference/hypothesis
  lengths, status/error, timestamp
- `configs` — saved endpoint presets

Open `ocr_eval.db` with any SQLite browser to query or export results.

## Files

- `app.py` — Flask server + API
- `db.py` — schema + all DB access (the recording layer)
- `metrics.py` — CER/WER/accuracy + word-diff (pure stdlib)
- `ocr_client.py` — calls the model endpoint
- `templates/index.html` — the UI
- `setup.py` / `run.sh` / `run.bat` — cross-platform setup + launch
