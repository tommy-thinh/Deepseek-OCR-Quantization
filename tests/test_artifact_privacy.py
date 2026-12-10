import json
from types import SimpleNamespace

from src import evaluate
from src.artifacts import redact_ocr_payload
from src.common import load_config


def test_legacy_provenance_redaction_preserves_benchmark_fields():
    old = {
        "merge_verification": {
            "unmerged_token_ids": [[123]],
            "merged_token_ids": [[456]],
            "greedy_tokens_identical": False,
            "merged_bf16_quality": {"paragraph": {"cer": 0.25}},
        },
        "reload_predictions": [{"id": "line/1", "prediction": "private output"}],
        "checks": [{"token_ids": [123], "reference": "private reference", "generated_tokens": 1}],
    }

    assert redact_ocr_payload(old) == {
        "merge_verification": {
            "greedy_tokens_identical": False,
            "merged_bf16_quality": {"paragraph": {"cer": 0.25}},
        },
        "checks": [{"generated_tokens": 1}],
    }


def test_evaluation_exports_numeric_metrics_without_raw_ocr(tmp_path, monkeypatch):
    cfg = load_config("configs/E0.yaml")
    sample = SimpleNamespace(id="line/test/1.jpg", level="line", text="private_label")
    model = SimpleNamespace(config=SimpleNamespace(_name_or_path=str(tmp_path)))
    monkeypatch.setattr(evaluate, "gpu_device", lambda: "cuda")
    monkeypatch.setattr(evaluate, "seed_all", lambda seed: None)
    monkeypatch.setattr(evaluate, "require_audit", lambda cfg: {"test_fingerprint": "fixture"})
    monkeypatch.setattr(evaluate, "index_split", lambda *args, **kwargs: [sample])
    monkeypatch.setattr(evaluate, "load_experiment", lambda *args, **kwargs: (model, None))
    monkeypatch.setattr(evaluate, "precision_report", lambda model: {})
    monkeypatch.setattr(evaluate, "environment", lambda: {"packages": {}})
    monkeypatch.setattr(evaluate.OCRCollator, "from_model", lambda *args: None)
    monkeypatch.setattr(evaluate, "predict", lambda *args: ("private_output", 3, [123, 456, 789]))
    cuda = evaluate.torch.cuda
    monkeypatch.setattr(cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(cuda, "max_memory_allocated", lambda device: 42)
    monkeypatch.setattr(cuda, "max_memory_reserved", lambda device: 42)
    monkeypatch.setattr(cuda, "get_device_name", lambda device: "fixture")

    output = tmp_path / "results"
    result = evaluate.evaluate(cfg, output, benchmark=False)
    assert result["quality"]["pooled"]["cer"] > 0
    assert result["inference"]["peak_allocated_bytes"] == 42
    assert set(path.name for path in output.iterdir()) == {
        "config.json", "environment.json", "error_analysis.json", "metrics.json", "precision.json", "summary.csv"
    }
    for path in output.glob("*.json"):
        content = path.read_text(encoding="utf-8")
        assert "private_label" not in content and "private_output" not in content
        data = json.loads(content)
        assert redact_ocr_payload(data) == data
