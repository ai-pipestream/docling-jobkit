"""Tests for typed PdfBackendOptions pass-through in docling-jobkit."""

import asyncio
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import pytest

from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.base_models import DocumentStream
from docling.datamodel.pipeline_options import PdfBackend, ProcessingPipeline
from docling.datamodel.service.options import ConvertDocumentsOptions
from docling.datamodel.service.requests import FileSourceRequest
from docling.datamodel.service.targets import InBodyTarget
from docling.document_converter import PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline

from docling_jobkit.convert.manager import (
    DoclingConverterManager,
    DoclingConverterManagerConfig,
    _hash_pdf_format_option,
)
from docling_jobkit.datamodel.task import Task, validate_task
from docling_jobkit.datamodel.task_meta import TaskType
from docling_jobkit.orchestrators.local.orchestrator import (
    LocalOrchestrator,
    LocalOrchestratorConfig,
)
from docling_jobkit.orchestrators.local.worker import AsyncLocalWorker
from docling_jobkit.orchestrators.ray.models import SliceConvertRequest
from docling_jobkit.orchestrators.serialization import dump_model_with_secrets


def _build_backend_options(
    *,
    password: Optional[str] = None,
    enforce_same_font: bool = True,
    do_char_normalization: bool = True,
) -> PdfBackendOptions:
    kwargs: dict[str, Any] = {"enforce_same_font": enforce_same_font}
    if password is not None:
        kwargs["password"] = password
    if "do_char_normalization" in PdfBackendOptions.model_fields:
        kwargs["do_char_normalization"] = do_char_normalization
    return PdfBackendOptions.model_validate(kwargs)


@pytest.mark.parametrize(
    "pipeline", [ProcessingPipeline.STANDARD, ProcessingPipeline.VLM]
)
def test_get_pdf_pipeline_opts_forwards_backend_options(pipeline: ProcessingPipeline):
    manager = DoclingConverterManager(DoclingConverterManagerConfig())
    backend_opts = _build_backend_options(
        password="s3cret",
        enforce_same_font=False,
        do_char_normalization=False,
    )
    opts = ConvertDocumentsOptions(pipeline=pipeline)
    fmt = manager.get_pdf_pipeline_opts(opts, pdf_backend_options=backend_opts)

    assert isinstance(fmt, PdfFormatOption)
    assert fmt.backend_options is backend_opts
    assert fmt.backend_options is not None
    assert fmt.backend_options.password is not None
    assert fmt.backend_options.password.get_secret_value() == "s3cret"
    assert fmt.backend_options.enforce_same_font is False
    if "do_char_normalization" in PdfBackendOptions.model_fields:
        assert getattr(fmt.backend_options, "do_char_normalization") is False
    if pipeline == ProcessingPipeline.VLM:
        assert fmt.pipeline_cls is VlmPipeline


def test_get_pdf_pipeline_opts_leaves_backend_options_none_by_default():
    manager = DoclingConverterManager(DoclingConverterManagerConfig())
    fmt = manager.get_pdf_pipeline_opts(ConvertDocumentsOptions())
    assert fmt.backend_options is None


def test_hash_pdf_format_option_with_secret_password_and_distinct_flags():
    manager = DoclingConverterManager(DoclingConverterManagerConfig())
    base_req = ConvertDocumentsOptions()

    fmt_default = manager.get_pdf_pipeline_opts(base_req)
    fmt_pw1_a = manager.get_pdf_pipeline_opts(
        base_req, pdf_backend_options=_build_backend_options(password="pw1")
    )
    fmt_pw1_b = manager.get_pdf_pipeline_opts(
        base_req, pdf_backend_options=_build_backend_options(password="pw1")
    )
    fmt_pw2 = manager.get_pdf_pipeline_opts(
        base_req, pdf_backend_options=_build_backend_options(password="pw2")
    )
    fmt_no_font = manager.get_pdf_pipeline_opts(
        base_req, pdf_backend_options=_build_backend_options(enforce_same_font=False)
    )

    h_default = _hash_pdf_format_option(fmt_default)
    h_pw1_a = _hash_pdf_format_option(fmt_pw1_a)
    h_pw1_b = _hash_pdf_format_option(fmt_pw1_b)
    h_pw2 = _hash_pdf_format_option(fmt_pw2)
    h_no_font = _hash_pdf_format_option(fmt_no_font)

    assert h_pw1_a == h_pw1_b
    assert len({h_default, h_pw1_a, h_pw2, h_no_font}) == 4

    if "do_char_normalization" in PdfBackendOptions.model_fields:
        fmt_no_norm = manager.get_pdf_pipeline_opts(
            base_req,
            pdf_backend_options=_build_backend_options(do_char_normalization=False),
        )
        h_no_norm = _hash_pdf_format_option(fmt_no_norm)
        assert h_no_norm not in {h_default, h_pw1_a, h_pw2, h_no_font}


def test_get_pdf_pipeline_opts_pypdfium2_validation():
    manager = DoclingConverterManager(DoclingConverterManagerConfig())

    fmt_pw = manager.get_pdf_pipeline_opts(
        ConvertDocumentsOptions(pdf_backend=PdfBackend.PYPDFIUM2),
        pdf_backend_options=_build_backend_options(password="pw1"),
    )
    assert fmt_pw.backend_options is not None
    assert fmt_pw.backend_options.password is not None
    assert fmt_pw.backend_options.password.get_secret_value() == "pw1"

    with pytest.raises(ValueError, match="enforce_same_font"):
        manager.get_pdf_pipeline_opts(
            ConvertDocumentsOptions(pdf_backend=PdfBackend.PYPDFIUM2),
            pdf_backend_options=_build_backend_options(enforce_same_font=False),
        )

    if "do_char_normalization" in PdfBackendOptions.model_fields:
        with pytest.raises(ValueError, match="do_char_normalization"):
            manager.get_pdf_pipeline_opts(
                ConvertDocumentsOptions(pdf_backend=PdfBackend.PYPDFIUM2),
                pdf_backend_options=_build_backend_options(do_char_normalization=False),
            )


def test_task_serialization_roundtrip_preserves_pdf_backend_options_and_secret():
    backend_opts = _build_backend_options(
        password="s3cret-password",
        enforce_same_font=False,
        do_char_normalization=False,
    )
    task = Task(
        task_id="task-roundtrip-1",
        task_type=TaskType.CONVERT,
        sources=[FileSourceRequest(filename="a.pdf", base64_string="JVBERi0xLjQK")],
        convert_options=ConvertDocumentsOptions(),
        pdf_backend_options=backend_opts,
    )
    payload = dump_model_with_secrets(task, serialize_as_any=True)
    restored = validate_task(payload, allow_external_plugins=False)

    assert restored.pdf_backend_options is not None
    assert restored.pdf_backend_options.password is not None
    assert restored.pdf_backend_options.password.get_secret_value() == "s3cret-password"
    assert restored.pdf_backend_options.enforce_same_font is False
    if "do_char_normalization" in PdfBackendOptions.model_fields:
        assert getattr(restored.pdf_backend_options, "do_char_normalization") is False


def test_slice_convert_request_carries_pdf_backend_options():
    backend_opts = _build_backend_options(
        password="slice-pw",
        enforce_same_font=False,
        do_char_normalization=False,
    )
    req = SliceConvertRequest(
        artifact_ref="ref-1",
        filename="big.pdf",
        options=ConvertDocumentsOptions(),
        pdf_backend_options=backend_opts,
        page_range=(1, 5),
        slice_index=0,
    )
    assert req.pdf_backend_options is not None
    assert req.pdf_backend_options.password is not None
    assert req.pdf_backend_options.password.get_secret_value() == "slice-pw"
    assert req.pdf_backend_options.enforce_same_font is False


@pytest.mark.asyncio
async def test_local_orchestrator_and_worker_forward_pdf_backend_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    manager = DoclingConverterManager(DoclingConverterManagerConfig())
    captured: list[Optional[PdfBackendOptions]] = []

    def fake_convert_documents(
        sources,
        options,
        headers=None,
        pdf_backend_options=None,
    ):
        del sources, options, headers
        captured.append(pdf_backend_options)
        return iter([])

    monkeypatch.setattr(manager, "convert_documents", fake_convert_documents)

    orchestrator = LocalOrchestrator(
        config=LocalOrchestratorConfig(num_workers=1, shared_models=True),
        converter_manager=manager,
    )
    backend_opts = _build_backend_options(
        password="worker-pw",
        enforce_same_font=False,
        do_char_normalization=False,
    )
    task = await orchestrator.enqueue(
        sources=[DocumentStream(name="sample.pdf", stream=BytesIO(b"%PDF-1.4"))],
        targets=[InBodyTarget()],
        convert_options=ConvertDocumentsOptions(),
        pdf_backend_options=backend_opts,
    )
    assert task.pdf_backend_options is backend_opts

    worker = AsyncLocalWorker(
        worker_id=0,
        orchestrator=orchestrator,
        use_shared_manager=True,
        scratch_dir=tmp_path,
    )
    worker_task = asyncio.create_task(worker.loop())
    try:
        for _ in range(50):
            if task.is_completed():
                break
            await asyncio.sleep(0.02)
    finally:
        worker_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker_task

    assert len(captured) == 1
    assert captured[0] is backend_opts
