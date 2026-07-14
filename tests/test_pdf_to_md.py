import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import fitz
import pytest

from pdf_to_md import (
    TranscriptionResult,
    call_model,
    conversion_summary,
    extract_tail,
    load_env_file,
    parse_pages,
    render_page_to_jpeg_b64,
    resolve_out_dir,
    response_to_text,
    response_to_usage,
    stitch_pages,
    transcribe_pdf,
)


def make_pdf(path: Path, pages: int = 2) -> None:
    doc = fitz.open()
    try:
        for index in range(pages):
            page = doc.new_page(width=200, height=120)
            page.insert_text((24, 48), f"Sample page {index + 1}", fontsize=14)
        doc.save(path)
    finally:
        doc.close()


def test_parse_pages_defaults_to_all_pages() -> None:
    assert parse_pages(None, 4) == [0, 1, 2, 3]


def test_parse_pages_supports_ranges_single_pages_and_open_ends() -> None:
    assert parse_pages("1-3, 5, 7-", 8) == [0, 1, 2, 4, 6, 7]


def test_parse_pages_rejects_invalid_ranges() -> None:
    with pytest.raises(ValueError, match="Invalid page range"):
        parse_pages("3-2", 5)

    with pytest.raises(ValueError, match="Invalid page number"):
        parse_pages("0", 5)


def test_extract_tail_collapses_whitespace_and_trims_to_limit() -> None:
    assert extract_tail(" alpha\n\n beta\tgamma ", max_chars=20) == "alpha beta gamma"
    assert extract_tail("abc def ghi", max_chars=7) == "def ghi"


def test_load_env_file_sets_values_without_overriding_shell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "# comment",
                "OPENAI_API_KEY=from-env-file",
                "export OPENAI_VISION_MODEL='test-model'",
                "INLINE_COMMENT=value # comment",
                "INVALID LINE",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "from-shell")
    monkeypatch.delenv("OPENAI_VISION_MODEL", raising=False)
    monkeypatch.delenv("INLINE_COMMENT", raising=False)

    assert load_env_file(env_path) is True

    assert os.environ["OPENAI_API_KEY"] == "from-shell"
    assert os.environ["OPENAI_VISION_MODEL"] == "test-model"
    assert os.environ["INLINE_COMMENT"] == "value"


def test_render_page_to_jpeg_b64_returns_jpeg_and_dimensions(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    make_pdf(pdf_path, pages=1)

    doc = fitz.open(pdf_path)
    try:
        image_b64, dims = render_page_to_jpeg_b64(
            doc=doc,
            page_index=0,
            dpi=72,
            jpeg_quality=80,
        )
    finally:
        doc.close()

    assert dims == (200, 120)
    assert base64.b64decode(image_b64).startswith(b"\xff\xd8")


def test_stitch_pages_adds_source_and_page_comments(tmp_path: Path) -> None:
    page1 = tmp_path / "page_0001.md"
    page2 = tmp_path / "page_0002.md"
    page1.write_text("# One\n", encoding="utf-8")
    page2.write_text("# Two\n", encoding="utf-8")

    stitched = stitch_pages([page1, page2], title="paper.pdf")

    assert "<!-- Transcribed from paper.pdf -->" in stitched
    assert "<!-- page 0001 -->" in stitched
    assert "# One" in stitched
    assert "<!-- page 0002 -->" in stitched
    assert "# Two" in stitched


def test_response_to_text_prefers_output_text() -> None:
    class Response:
        output_text = " hello "

    assert response_to_text(Response()) == "hello"


def test_response_to_text_rejects_empty_response_instead_of_serializing_it() -> None:
    class EmptyText:
        type = "output_text"
        text = ""

    class Message:
        content = [EmptyText()]

    class Response:
        output_text = ""
        output = [Message()]

        def __str__(self) -> str:
            return "Response(id='secret-response-object')"

    with pytest.raises(ValueError, match="no transcription text"):
        response_to_text(Response())


def test_response_to_usage_serializes_sdk_objects() -> None:
    class Usage:
        def model_dump(self, exclude_none: bool = False) -> dict[str, object]:
            assert exclude_none is True
            return {
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
                "details": {"cached_tokens": None, "image_tokens": 80},
            }

    class Response:
        usage = Usage()

    assert response_to_usage(Response()) == {
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
        "details": {"image_tokens": 80},
    }


def test_call_model_returns_markdown_usage_and_response_id() -> None:
    class Usage:
        def model_dump(self, exclude_none: bool = False) -> dict[str, int]:
            return {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            }

    class Response:
        id = "resp_123"
        output_text = " page markdown "
        usage = Usage()

    class Responses:
        def create(self, **_kwargs: object) -> Response:
            return Response()

    class Client:
        responses = Responses()

    result = call_model(
        client=Client(),
        model="test-model",
        image_b64="abc",
        prompt="prompt",
        detail="high",
        request_timeout=1,
    )

    assert result.markdown == "page markdown"
    assert result.response_id == "resp_123"
    assert result.usage == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }


def test_resolve_out_dir_defaults_to_pdf_stem() -> None:
    assert resolve_out_dir(Path("paper.pdf"), None) == Path("paper_md")
    assert resolve_out_dir(Path("paper.pdf"), Path("custom")) == Path("custom")


def test_transcribe_pdf_writes_pages_manifest_combined_and_images(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    out_dir = tmp_path / "out"
    make_pdf(pdf_path, pages=2)

    calls: list[str] = []

    def transcriber(_image_b64: str, prompt: str) -> str:
        calls.append(prompt)
        page_line = prompt.splitlines()[0]
        return f"## {page_line}\n\nBody {len(calls)}"

    combined_path = transcribe_pdf(
        pdf_path=pdf_path,
        out_dir=out_dir,
        model="test-model",
        dpi=72,
        jpeg_quality=80,
        detail="high",
        pages_spec="1-2",
        keep_images=True,
        transcriber=transcriber,
        show_progress=False,
    )

    assert len(calls) == 2
    assert "Previous page ended with this text" in calls[1]
    assert (out_dir / "pages" / "page_0001.md").read_text(encoding="utf-8").startswith("## Transcribe page 1")
    assert (out_dir / "pages" / "page_0002.md").read_text(encoding="utf-8").startswith("## Transcribe page 2")
    assert (out_dir / "images" / "page_0001.jpg").exists()
    assert (out_dir / "images" / "page_0002.jpg").exists()

    combined = combined_path.read_text(encoding="utf-8")
    assert "<!-- Transcribed from paper.pdf -->" in combined
    assert "<!-- page 0001 -->" in combined
    assert "<!-- page 0002 -->" in combined

    records = [
        json.loads(line)
        for line in (out_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["page"] for record in records] == [1, 2]
    assert records[0]["image_dimensions"] == {"width": 200, "height": 120}
    assert records[0]["model"] == "test-model"


def test_transcribe_pdf_records_usage_when_transcriber_returns_result(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    out_dir = tmp_path / "out"
    make_pdf(pdf_path, pages=1)

    def transcriber(_image_b64: str, prompt: str) -> TranscriptionResult:
        return TranscriptionResult(
            markdown=f"## {prompt.splitlines()[0]}",
            usage={
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
            },
            response_id="resp_test",
        )

    transcribe_pdf(
        pdf_path=pdf_path,
        out_dir=out_dir,
        model="test-model",
        dpi=72,
        jpeg_quality=80,
        detail="high",
        transcriber=transcriber,
        show_progress=False,
    )

    record = json.loads((out_dir / "manifest.jsonl").read_text(encoding="utf-8"))
    assert record["response_id"] == "resp_test"
    assert record["usage"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120,
    }


def test_transcribe_pdf_resume_skips_existing_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    out_dir = tmp_path / "out"
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True)
    make_pdf(pdf_path, pages=2)
    (pages_dir / "page_0001.md").write_text("Existing page one\n", encoding="utf-8")

    calls: list[str] = []

    def transcriber(_image_b64: str, prompt: str) -> str:
        calls.append(prompt)
        return "New page two"

    combined_path = transcribe_pdf(
        pdf_path=pdf_path,
        out_dir=out_dir,
        model="test-model",
        dpi=72,
        jpeg_quality=80,
        detail="high",
        pages_spec="1-2",
        resume=True,
        transcriber=transcriber,
        show_progress=False,
    )

    assert len(calls) == 1
    assert "Existing page one" in calls[0]
    combined = combined_path.read_text(encoding="utf-8")
    assert "Existing page one" in combined
    assert "New page two" in combined


def test_transcribe_pdf_non_resume_resets_generated_outputs(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    out_dir = tmp_path / "out"
    make_pdf(pdf_path, pages=2)

    def transcriber(_image_b64: str, prompt: str) -> str:
        return f"## {prompt.splitlines()[0]}"

    transcribe_pdf(
        pdf_path=pdf_path,
        out_dir=out_dir,
        model="test-model",
        dpi=72,
        jpeg_quality=80,
        detail="high",
        pages_spec="1-2",
        keep_images=True,
        transcriber=transcriber,
        show_progress=False,
    )

    transcribe_pdf(
        pdf_path=pdf_path,
        out_dir=out_dir,
        model="test-model",
        dpi=72,
        jpeg_quality=80,
        detail="high",
        pages_spec="1",
        keep_images=False,
        transcriber=transcriber,
        show_progress=False,
    )

    assert sorted(path.name for path in (out_dir / "pages").glob("page_*.md")) == ["page_0001.md"]
    assert not list((out_dir / "images").glob("page_*.jpg"))
    records = [
        json.loads(line)
        for line in (out_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["page"] for record in records] == [1]


def test_transcribe_pdf_invalid_pages_does_not_reset_existing_outputs(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    out_dir = tmp_path / "out"
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True)
    make_pdf(pdf_path, pages=1)
    existing_page = pages_dir / "page_0001.md"
    existing_manifest = out_dir / "manifest.jsonl"
    existing_page.write_text("existing\n", encoding="utf-8")
    existing_manifest.write_text('{"page": 1}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid page number"):
        transcribe_pdf(
            pdf_path=pdf_path,
            out_dir=out_dir,
            model="test-model",
            dpi=72,
            jpeg_quality=80,
            detail="high",
            pages_spec="2",
            transcriber=lambda _image_b64, _prompt: "unused",
            show_progress=False,
        )

    assert existing_page.read_text(encoding="utf-8") == "existing\n"
    assert existing_manifest.read_text(encoding="utf-8") == '{"page": 1}\n'


def test_transcribe_pdf_parallel_writes_pages_in_final_order(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    out_dir = tmp_path / "out"
    make_pdf(pdf_path, pages=3)

    calls: list[str] = []

    def transcriber(_image_b64: str, prompt: str) -> str:
        calls.append(prompt)
        page_line = prompt.splitlines()[0]
        return f"## {page_line}"

    combined_path = transcribe_pdf(
        pdf_path=pdf_path,
        out_dir=out_dir,
        model="test-model",
        dpi=72,
        jpeg_quality=80,
        detail="high",
        pages_spec="1-3",
        transcriber=transcriber,
        show_progress=False,
        workers=2,
    )

    assert len(calls) == 3
    assert all("Previous page ended with this text" not in prompt for prompt in calls)

    combined = combined_path.read_text(encoding="utf-8")
    assert combined.index("<!-- page 0001 -->") < combined.index("<!-- page 0002 -->")
    assert combined.index("<!-- page 0002 -->") < combined.index("<!-- page 0003 -->")

    records = [
        json.loads(line)
        for line in (out_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert sorted(record["page"] for record in records) == [1, 2, 3]


def test_transcribe_pdf_writes_progress_jsonl(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    out_dir = tmp_path / "out"
    progress_path = tmp_path / "progress.jsonl"
    make_pdf(pdf_path, pages=2)

    def transcriber(_image_b64: str, prompt: str) -> str:
        return f"## {prompt.splitlines()[0]}"

    transcribe_pdf(
        pdf_path=pdf_path,
        out_dir=out_dir,
        model="test-model",
        dpi=72,
        jpeg_quality=80,
        detail="high",
        transcriber=transcriber,
        show_progress=False,
        progress_jsonl=progress_path,
    )

    events = [
        json.loads(line)
        for line in progress_path.read_text(encoding="utf-8").splitlines()
    ]
    assert events[0]["event"] == "started"
    assert [event["page"] for event in events if event["event"] == "page_completed"] == [1, 2]
    assert events[-1]["event"] == "completed"


def test_transcribe_pdf_rejects_progress_jsonl_at_manifest_path(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    out_dir = tmp_path / "out"
    make_pdf(pdf_path, pages=1)

    with pytest.raises(ValueError, match="--progress-jsonl"):
        transcribe_pdf(
            pdf_path=pdf_path,
            out_dir=out_dir,
            model="test-model",
            dpi=72,
            jpeg_quality=80,
            detail="high",
            transcriber=lambda _image_b64, _prompt: "unused",
            show_progress=False,
            progress_jsonl=out_dir / "manifest.jsonl",
        )


def test_conversion_summary_counts_outputs(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    out_dir = tmp_path / "out"
    make_pdf(pdf_path, pages=1)

    def transcriber(_image_b64: str, prompt: str) -> str:
        return f"## {prompt.splitlines()[0]}"

    combined_path = transcribe_pdf(
        pdf_path=pdf_path,
        out_dir=out_dir,
        model="test-model",
        dpi=72,
        jpeg_quality=80,
        detail="high",
        keep_images=True,
        transcriber=transcriber,
        show_progress=False,
    )

    summary = conversion_summary(
        pdf_path=pdf_path,
        out_dir=out_dir,
        combined_path=combined_path,
        model="test-model",
        detail="high",
        dpi=72,
        workers=1,
    )

    assert summary["ok"] is True
    assert summary["page_files"] == 1
    assert summary["image_files"] == 1
    assert summary["manifest_records"] == 1
    assert summary["markdown"] == str(combined_path)


def test_cli_json_output_uses_default_out_dir(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    script_path = Path(__file__).parents[1] / "pdf_to_md.py"
    make_pdf(pdf_path, pages=1)

    result = subprocess.run(
        [
            sys.executable,
            str(script_path),
            str(pdf_path),
            "--mock",
            "--pages",
            "1",
            "--dpi",
            "72",
            "--json",
        ],
        check=True,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    summary = json.loads(result.stdout)
    assert summary["ok"] is True
    assert summary["out"] == "paper_md"
    assert summary["page_files"] == 1
    assert (tmp_path / "paper_md" / "paper.md").exists()
