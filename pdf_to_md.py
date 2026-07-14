#!/usr/bin/env python3
"""
Convert an academic PDF to Markdown by rendering each page as an image
and asking a vision model to transcribe it.

Outputs:
  out/
    pages/page_0001.md
    pages/page_0002.md
    paper.md
    manifest.jsonl

Requires:
  pip install openai pymupdf pillow tqdm
  export OPENAI_API_KEY=...
  # or put OPENAI_API_KEY=... in .env
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from PIL import Image
from tqdm import tqdm


ENV_VAR_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
__version__ = "0.2.0"


SYSTEM_PROMPT = """You are a careful academic paper transcription engine.

Your job is to transcribe exactly what is visible on the page image into clean Markdown.

Rules:
- Do not summarize.
- Do not add information that is not visible.
- Preserve section headings, paragraph order, citations, footnotes, and captions.
- Preserve equations as LaTeX.
  - Inline math: $...$
  - Display math: $$...$$
- Preserve equation numbers when visible.
- Preserve tables as Markdown tables when simple.
- For complex tables, use HTML tables.
- Preserve figure captions.
- For figures/diagrams, include a placeholder like:
  [Figure: brief description of visible figure, plus any readable labels/text]
- Remove repeated page headers/footers only if they are clearly not part of the paper body.
- Do not include page numbers unless they are necessary for citations or footnotes.
- If no meaningful document content is visible, output exactly: [No document content on this page.]
- Do not wrap the answer in code fences.
- Output Markdown only.
"""


@dataclass(frozen=True)
class TranscriptionResult:
    markdown: str
    usage: dict[str, Any] | None = None
    response_id: str | None = None


Transcriber = Callable[[str, str], str | TranscriptionResult]


def load_env_file(path: Path) -> bool:
    """
    Load simple KEY=VALUE lines from a .env file without overriding the shell.
    Supports comments, optional "export", and single- or double-quoted values.
    """
    if not path.exists():
        return False

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not ENV_VAR_NAME.match(key):
            continue

        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()

        os.environ.setdefault(key, value)

    return True


def load_default_env_files() -> None:
    cwd_env = Path.cwd() / ".env"
    script_env = Path(__file__).resolve().with_name(".env")

    load_env_file(cwd_env)
    if cwd_env.resolve() != script_env.resolve():
        load_env_file(script_env)


def page_prompt(page_num: int, total_pages: int, previous_tail: str = "") -> str:
    tail_note = ""
    if previous_tail:
        tail_note = f"""
Previous page ended with this text. Use it only to avoid duplicating or breaking a continued paragraph; do not invent missing content:

{previous_tail}
"""

    return f"""Transcribe page {page_num} of {total_pages} from this academic paper into Markdown.

{tail_note}

If the page has no meaningful document content, return exactly: [No document content on this page.]
Return only the Markdown transcription for this page.
"""


def parse_pages(spec: str | None, total_pages: int) -> list[int]:
    """
    Parse page specs like:
      None          -> all pages
      "1-3,7,10-"   -> pages 1,2,3,7,10..end
      "5"           -> page 5

    Returns zero-based page indexes.
    """
    if total_pages < 1:
        raise ValueError("total_pages must be at least 1")

    if not spec:
        return list(range(total_pages))

    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue

        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s) if start_s else 1
            end = int(end_s) if end_s else total_pages
            if start < 1 or end > total_pages or start > end:
                raise ValueError(f"Invalid page range: {part}")
            pages.update(range(start - 1, end))
        else:
            page = int(part)
            if page < 1 or page > total_pages:
                raise ValueError(f"Invalid page number: {page}")
            pages.add(page - 1)

    if not pages:
        raise ValueError("No pages selected")

    return sorted(pages)


def validate_render_options(dpi: int, jpeg_quality: int) -> None:
    if dpi < 36:
        raise ValueError("--dpi must be at least 36")
    if jpeg_quality < 1 or jpeg_quality > 95:
        raise ValueError("--jpeg-quality must be between 1 and 95")


def validate_workers(workers: int) -> None:
    if workers < 1:
        raise ValueError("--workers must be at least 1")


def render_page_to_jpeg_b64(
    doc: fitz.Document,
    page_index: int,
    dpi: int,
    jpeg_quality: int,
) -> tuple[str, tuple[int, int]]:
    """
    Render one PDF page to JPEG and return Base64 + dimensions.
    """
    validate_render_options(dpi, jpeg_quality)

    page = doc[page_index]
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)

    pix = page.get_pixmap(
        matrix=matrix,
        colorspace=fitz.csRGB,
        alpha=False,
        annots=True,
    )

    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    # Keep payload manageable while preserving text.
    buf = io.BytesIO()
    img.save(
        buf,
        format="JPEG",
        quality=jpeg_quality,
        optimize=True,
        progressive=True,
    )
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return b64, (pix.width, pix.height)


def extract_tail(markdown: str, max_chars: int = 900) -> str:
    """
    Keep a small tail from previous page to reduce duplicate or broken paragraphs.
    Avoid sending a huge page back into the next request.
    """
    text = re.sub(r"\s+", " ", markdown).strip()
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def response_to_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return str(text).strip()

    chunks: list[str] = []
    for output in getattr(response, "output", []) or []:
        for content in getattr(output, "content", []) or []:
            content_type = getattr(content, "type", None)
            if content_type in {"output_text", "text"}:
                chunk = getattr(content, "text", "")
                if chunk:
                    chunks.append(str(chunk))

    if chunks:
        return "".join(chunks).strip()

    raise ValueError("Model response contained no transcription text")


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {
            str(key): to_jsonable(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return to_jsonable(value.model_dump(exclude_none=True))
    if hasattr(value, "to_dict"):
        return to_jsonable(value.to_dict())
    if hasattr(value, "__dict__"):
        return {
            key: to_jsonable(item)
            for key, item in vars(value).items()
            if not key.startswith("_") and item is not None
        }
    return str(value)


def response_to_usage(response: Any) -> dict[str, Any] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    jsonable = to_jsonable(usage)
    if isinstance(jsonable, dict):
        return jsonable
    return {"value": jsonable}


def normalize_transcription(result: str | TranscriptionResult) -> TranscriptionResult:
    if isinstance(result, TranscriptionResult):
        return result
    return TranscriptionResult(markdown=str(result))


def call_model(
    client: Any,
    model: str,
    image_b64: str,
    prompt: str,
    detail: str,
    request_timeout: float,
    max_retries: int = 6,
) -> TranscriptionResult:
    """
    Call the OpenAI Responses API with a Base64 JPEG image.
    Retries transient failures with exponential backoff.
    """
    last_err: Exception | None = None

    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "input_text",
                                "text": SYSTEM_PROMPT,
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": prompt,
                            },
                            {
                                "type": "input_image",
                                "image_url": f"data:image/jpeg;base64,{image_b64}",
                                "detail": detail,
                            },
                        ],
                    },
                ],
                timeout=request_timeout,
            )

            response_id = getattr(response, "id", None)
            return TranscriptionResult(
                markdown=response_to_text(response),
                usage=response_to_usage(response),
                response_id=str(response_id) if response_id else None,
            )

        except Exception as exc:
            last_err = exc
            if attempt == max_retries - 1:
                break
            sleep_s = min(60, 2**attempt)
            print(
                f"Model call failed on attempt {attempt + 1}/{max_retries}: {exc}. "
                f"Retrying in {sleep_s}s...",
                file=sys.stderr,
            )
            time.sleep(sleep_s)

    raise RuntimeError(f"Model call failed after {max_retries} attempts") from last_err


def stitch_pages(page_files: Iterable[Path], title: str) -> str:
    parts: list[str] = [f"<!-- Transcribed from {title} -->\n"]
    for page_file in page_files:
        match = re.search(r"page_(\d+)\.md$", page_file.name)
        label = match.group(1) if match else page_file.stem

        text = page_file.read_text(encoding="utf-8").strip()
        parts.append(f"\n\n<!-- page {label} -->\n\n{text}\n")

    return "\n".join(parts).strip() + "\n"


def append_jsonl(path: Path, record: dict[str, Any], lock: threading.Lock | None = None) -> None:
    def write() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    if lock is None:
        write()
    else:
        with lock:
            write()


def count_jsonl_records(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def progress_record(event: str, **fields: Any) -> dict[str, Any]:
    return {
        "event": event,
        "time": time.time(),
        **fields,
    }


def manifest_record(
    page_num: int,
    page_md_path: Path,
    dims: tuple[int, int],
    dpi: int,
    detail: str,
    model: str,
    usage: dict[str, Any] | None = None,
    response_id: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "page": page_num,
        "file": str(page_md_path),
        "image_dimensions": {
            "width": dims[0],
            "height": dims[1],
        },
        "dpi": dpi,
        "detail": detail,
        "model": model,
    }
    if response_id is not None:
        record["response_id"] = response_id
    if usage is not None:
        record["usage"] = usage
    return record


def build_client() -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The openai package is required for live transcription. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    return OpenAI()


def prepare_run_files(
    manifest_path: Path,
    pages_dir: Path,
    images_dir: Path,
    combined_path: Path,
    progress_jsonl: Path | None,
    resume: bool,
) -> None:
    if progress_jsonl is not None and progress_jsonl.resolve() == manifest_path.resolve():
        raise ValueError("--progress-jsonl must be different from manifest.jsonl")

    if not resume and manifest_path.exists():
        manifest_path.unlink()
    if not resume:
        for path in pages_dir.glob("page_*.md"):
            path.unlink()
        for path in images_dir.glob("page_*.jpg"):
            path.unlink()
        if combined_path.exists():
            combined_path.unlink()

    if progress_jsonl is not None and progress_jsonl.exists():
        progress_jsonl.unlink()


def stitch_selected_pages(
    pages_dir: Path,
    page_indexes: Iterable[int],
    title: str,
    combined_path: Path,
) -> list[Path]:
    page_files = [
        pages_dir / f"page_{index + 1:04d}.md"
        for index in page_indexes
        if (pages_dir / f"page_{index + 1:04d}.md").exists()
    ]
    combined_path.write_text(stitch_pages(page_files, title=title), encoding="utf-8")
    return page_files


def transcribe_pdf(
    pdf_path: Path,
    out_dir: Path,
    model: str,
    dpi: int,
    jpeg_quality: int,
    detail: str,
    request_timeout: float = 180.0,
    pages_spec: str | None = None,
    resume: bool = False,
    keep_images: bool = False,
    transcriber: Transcriber | None = None,
    show_progress: bool = True,
    workers: int = 1,
    progress_jsonl: Path | None = None,
) -> Path:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    validate_render_options(dpi, jpeg_quality)
    validate_workers(workers)

    out_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    images_dir = out_dir / "images"
    if keep_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.jsonl"
    combined_path = out_dir / f"{pdf_path.stem}.md"
    progress_lock = threading.Lock()

    def emit_progress(event: str, **fields: Any) -> None:
        if progress_jsonl is not None:
            append_jsonl(
                progress_jsonl,
                progress_record(event, **fields),
                lock=progress_lock,
            )

    def emit_completed(page_files: list[Path]) -> None:
        emit_progress(
            "completed",
            markdown=str(combined_path),
            pages_dir=str(pages_dir),
            manifest=str(manifest_path),
            pages_written=len(page_files),
        )

    doc = fitz.open(pdf_path)
    try:
        total_pages = len(doc)
        page_indexes = parse_pages(pages_spec, total_pages)
        prepare_run_files(
            manifest_path=manifest_path,
            pages_dir=pages_dir,
            images_dir=images_dir,
            combined_path=combined_path,
            progress_jsonl=progress_jsonl,
            resume=resume,
        )
        emit_progress(
            "started",
            pdf=str(pdf_path),
            out=str(out_dir),
            total_pages=total_pages,
            selected_pages=[index + 1 for index in page_indexes],
            model=model,
            detail=detail,
            dpi=dpi,
            workers=workers,
        )
        previous_tail = ""

        if transcriber is None:
            client_state = threading.local()

            def get_client() -> Any:
                client = getattr(client_state, "client", None)
                if client is None:
                    client = build_client()
                    client_state.client = client
                return client

            transcriber = lambda image_b64, prompt: call_model(
                client=get_client(),
                model=model,
                image_b64=image_b64,
                prompt=prompt,
                detail=detail,
                request_timeout=request_timeout,
            )

        if workers > 1:
            page_jobs: list[int] = []
            for page_index in page_indexes:
                page_num = page_index + 1
                page_md_path = pages_dir / f"page_{page_num:04d}.md"
                if resume and page_md_path.exists() and page_md_path.stat().st_size > 0:
                    emit_progress(
                        "page_skipped",
                        page=page_num,
                        file=str(page_md_path),
                    )
                    continue
                page_jobs.append(page_index)

            def transcribe_page(page_index: int) -> dict[str, Any]:
                page_num = page_index + 1
                page_md_path = pages_dir / f"page_{page_num:04d}.md"

                worker_doc = fitz.open(pdf_path)
                try:
                    image_b64, dims = render_page_to_jpeg_b64(
                        doc=worker_doc,
                        page_index=page_index,
                        dpi=dpi,
                        jpeg_quality=jpeg_quality,
                    )
                finally:
                    worker_doc.close()

                if keep_images:
                    img_bytes = base64.b64decode(image_b64)
                    (images_dir / f"page_{page_num:04d}.jpg").write_bytes(img_bytes)

                prompt = page_prompt(page_num=page_num, total_pages=total_pages)
                result = normalize_transcription(transcriber(image_b64, prompt))
                page_md_path.write_text(result.markdown.rstrip() + "\n", encoding="utf-8")
                return manifest_record(
                    page_num=page_num,
                    page_md_path=page_md_path,
                    dims=dims,
                    dpi=dpi,
                    detail=detail,
                    model=model,
                    usage=result.usage,
                    response_id=result.response_id,
                )

            progress = (
                tqdm(total=len(page_jobs), desc=f"Transcribing pages ({workers} workers)")
                if show_progress
                else None
            )
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(transcribe_page, page_index) for page_index in page_jobs]
                try:
                    for future in as_completed(futures):
                        record = future.result()
                        append_jsonl(manifest_path, record)
                        emit_progress(
                            "page_completed",
                            page=record["page"],
                            file=record["file"],
                            image_dimensions=record["image_dimensions"],
                        )
                        if progress is not None:
                            progress.update(1)
                except Exception:
                    for future in futures:
                        future.cancel()
                    raise
                finally:
                    if progress is not None:
                        progress.close()

            page_files = stitch_selected_pages(
                pages_dir=pages_dir,
                page_indexes=page_indexes,
                title=pdf_path.name,
                combined_path=combined_path,
            )
            emit_completed(page_files)
            return combined_path

        iterator = tqdm(page_indexes, desc="Transcribing pages") if show_progress else page_indexes
        for page_index in iterator:
            page_num = page_index + 1
            page_md_path = pages_dir / f"page_{page_num:04d}.md"

            if resume and page_md_path.exists() and page_md_path.stat().st_size > 0:
                previous_tail = extract_tail(page_md_path.read_text(encoding="utf-8"))
                emit_progress(
                    "page_skipped",
                    page=page_num,
                    file=str(page_md_path),
                )
                continue

            image_b64, dims = render_page_to_jpeg_b64(
                doc=doc,
                page_index=page_index,
                dpi=dpi,
                jpeg_quality=jpeg_quality,
            )

            if keep_images:
                img_bytes = base64.b64decode(image_b64)
                (images_dir / f"page_{page_num:04d}.jpg").write_bytes(img_bytes)

            prompt = page_prompt(
                page_num=page_num,
                total_pages=total_pages,
                previous_tail=previous_tail,
            )

            result = normalize_transcription(transcriber(image_b64, prompt))
            page_md_path.write_text(result.markdown.rstrip() + "\n", encoding="utf-8")
            previous_tail = extract_tail(result.markdown)

            append_jsonl(
                manifest_path,
                manifest_record(
                    page_num=page_num,
                    page_md_path=page_md_path,
                    dims=dims,
                    dpi=dpi,
                    detail=detail,
                    model=model,
                    usage=result.usage,
                    response_id=result.response_id,
                ),
            )
            emit_progress(
                "page_completed",
                page=page_num,
                file=str(page_md_path),
                image_dimensions={
                    "width": dims[0],
                    "height": dims[1],
                },
            )

        page_files = stitch_selected_pages(
            pages_dir=pages_dir,
            page_indexes=page_indexes,
            title=pdf_path.name,
            combined_path=combined_path,
        )
        emit_completed(page_files)
    finally:
        doc.close()

    return combined_path


def resolve_out_dir(pdf_path: Path, out_dir: Path | None) -> Path:
    if out_dir is not None:
        return out_dir
    return Path(f"{pdf_path.stem}_md")


def conversion_summary(
    pdf_path: Path,
    out_dir: Path,
    combined_path: Path,
    model: str,
    detail: str,
    dpi: int,
    workers: int,
) -> dict[str, Any]:
    pages_dir = out_dir / "pages"
    images_dir = out_dir / "images"
    manifest_path = out_dir / "manifest.jsonl"
    page_count = len(list(pages_dir.glob("page_*.md"))) if pages_dir.exists() else 0
    image_count = len(list(images_dir.glob("page_*.jpg"))) if images_dir.exists() else 0
    manifest_records = count_jsonl_records(manifest_path)

    return {
        "ok": True,
        "pdf": str(pdf_path),
        "out": str(out_dir),
        "markdown": str(combined_path),
        "pages_dir": str(pages_dir),
        "images_dir": str(images_dir) if images_dir.exists() else None,
        "manifest": str(manifest_path),
        "model": model,
        "detail": detail,
        "dpi": dpi,
        "workers": workers,
        "page_files": page_count,
        "image_files": image_count,
        "manifest_records": manifest_records,
    }


def main() -> int:
    load_default_env_files()

    parser = argparse.ArgumentParser(
        description="Transcribe a PDF to Markdown page-by-page using a vision LLM."
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument("pdf", type=Path, help="Input PDF path")
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=None,
        help="Output directory. Defaults to <pdf-stem>_md.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_VISION_MODEL", "gpt-5.5"),
        help="OpenAI model name",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="PDF render DPI. Try 200-250 for papers; 300 for tiny/scanned text.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=88,
        help="JPEG quality, 1-95. Higher means larger payloads.",
    )
    parser.add_argument(
        "--detail",
        choices=["low", "high", "original", "auto"],
        default="high",
        help="Vision detail level. Use original for dense tiny text/math.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=180.0,
        help="Seconds to wait for one OpenAI request before retrying.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of pages to transcribe concurrently. Use 1 to preserve page-to-page context.",
    )
    parser.add_argument(
        "--pages",
        default=None,
        help='Page range, e.g. "1-3,7,10-". Defaults to all pages.',
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip pages that already have non-empty Markdown files.",
    )
    parser.add_argument(
        "--keep-images",
        action="store_true",
        help="Save rendered page JPEGs for audit/debugging.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Render pages and write deterministic mock Markdown instead of calling OpenAI.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress bars and human-readable success output.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a single machine-readable JSON result to stdout.",
    )
    parser.add_argument(
        "--progress-jsonl",
        type=Path,
        default=None,
        help="Write machine-readable progress events to this JSONL file.",
    )

    args = parser.parse_args()
    out_dir = resolve_out_dir(args.pdf, args.out)

    try:
        transcriber = None
        if args.mock:
            transcriber = lambda _image_b64, prompt: f"[Mock transcription]\n\n{prompt.splitlines()[0]}"

        combined_path = transcribe_pdf(
            pdf_path=args.pdf,
            out_dir=out_dir,
            model=args.model,
            dpi=args.dpi,
            jpeg_quality=args.jpeg_quality,
            detail=args.detail,
            request_timeout=args.request_timeout,
            pages_spec=args.pages,
            resume=args.resume,
            keep_images=args.keep_images,
            transcriber=transcriber,
            workers=args.workers,
            show_progress=not args.quiet and not args.json,
            progress_jsonl=args.progress_jsonl,
        )
    except Exception as exc:
        if args.progress_jsonl is not None:
            append_jsonl(
                args.progress_jsonl,
                progress_record("failed", error=str(exc)),
            )
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(exc, file=sys.stderr)
        return 1

    summary = conversion_summary(
        pdf_path=args.pdf,
        out_dir=out_dir,
        combined_path=combined_path,
        model=args.model,
        detail=args.detail,
        dpi=args.dpi,
        workers=args.workers,
    )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    elif not args.quiet:
        print("\nDone.")
        print(f"Pages:    {out_dir / 'pages'}")
        print(f"Markdown: {combined_path}")
        print(f"Manifest: {out_dir / 'manifest.jsonl'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
