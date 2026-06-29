# pdf-to-md

Convert PDFs to Markdown using vision models.

## Install

```bash
python -m pip install -r requirements.txt
```

Or install the CLI command locally:

```bash
python -m pip install -e .
```

Put your API key in `.env`:

```dotenv
OPENAI_API_KEY=sk-...
```

You can also set it in your shell with `export OPENAI_API_KEY="sk-..."`.
Shell environment variables take precedence over `.env`.

## Run

```bash
pdf-to-md paper.pdf -o paper_md
```

Direct script execution also works:

```bash
python pdf_to_md.py paper.pdf -o paper_md
```

For dense math or tiny text:

```bash
pdf-to-md paper.pdf -o paper_md --dpi 250 --detail original
```

Transcribe multiple pages concurrently:

```bash
pdf-to-md paper.pdf -o paper_md --workers 4
```

Parallel mode treats pages independently, so it does not pass the previous page
tail into the next prompt. Start with `--workers 3` or `--workers 4`; back off
if you hit rate limits or timeouts.

Resume a failed run:

```bash
pdf-to-md paper.pdf -o paper_md --resume
```

If an API request hangs or times out, rerun with `--resume`. You can tune the
per-page request timeout:

```bash
pdf-to-md paper.pdf -o paper_md --resume --request-timeout 180
```

Smoke-test rendering and output files without an API call:

```bash
pdf-to-md paper.pdf -o paper_md --mock --pages 1
```

## Agent/background usage

For automation, use JSON output and a progress JSONL file:

```bash
pdf-to-md paper.pdf \
  --model gpt-5.5 \
  --workers 4 \
  --resume \
  --quiet \
  --json \
  --progress-jsonl paper.progress.jsonl
```

The command exits `0` on success and `1` on failure. With `--json`, stdout is a
single JSON object containing the combined Markdown path, page directory,
manifest path, model, settings, and output counts. `--progress-jsonl` records
events such as `started`, `page_completed`, `page_skipped`, `completed`, and
`failed`.

If `--out` is omitted, output goes to `<pdf-stem>_md`.

`manifest.jsonl` records one row per transcribed page. For live OpenAI calls,
each row includes the API `response_id` and exact response `usage` object when
the API returns it, so you can compute costs after a run.

## Test

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```
