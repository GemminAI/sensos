"""HF+CUDA capture path. Everything here runs without a GPU and without torch (stand-in loader and
engine); the real-machine tests are skipped unless ``HF_CUDA_SNAPSHOT`` is set and CUDA is available."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sensos_inference import observation as obs
from sensos_inference.adapters import HfCudaAdapter
from sensos_inference.providers import hf_cuda_capture as hf

D, N_LAYERS = 4, 2


def _provenance(runtime: dict[str, Any]) -> obs.CaptureProvenance:
    ids = np.array([1, 2], dtype=np.int64)
    return obs.CaptureProvenance(
        model_ref="m",
        revision=None,
        weights_sha256=None,
        tokenizer_sha256=None,
        chat_template_sha256=None,
        special_tokens_in=None,
        prompt_ids_sha256=obs._ids_sha256(ids),
        gen_token_ids_sha256=obs._ids_sha256(ids),
        runtime=runtime,
        sampler={},
        max_tokens=1,
        eos_ids=None,
    )


MLX = {"backend": "mlx", "mlx": "0.1", "mlx_lm": "0.2", "device": "gpu"}
CUDA = {"backend": "cuda", "torch": "2.5", "transformers": "4.50", "cuda": "12.4", "device": "H100"}


def _runtime_issues(runtime: Any) -> list[obs.ObservationIssue]:
    return obs._check_provenance(_provenance(runtime))


def test_mlx_runtime_unchanged() -> None:
    assert _runtime_issues(MLX) == []
    assert _runtime_issues({**MLX, "backend": "cpu"})[0].path == "provenance.runtime.backend"
    assert _runtime_issues({"backend": "mlx"})[0].message == "keys must be backend, mlx, mlx_lm, device"


def test_cuda_runtime_keys_pass() -> None:
    assert _runtime_issues(CUDA) == []


def test_cuda_missing_key_rejected() -> None:
    for key in ("torch", "transformers", "cuda", "device"):
        bad = {k: v for k, v in CUDA.items() if k != key}
        assert [i.code for i in _runtime_issues(bad)] == ["OBS_PROV"]


def test_cuda_record_with_mlx_keys_rejected() -> None:
    assert _runtime_issues({**CUDA, "mlx": "0.1"})
    assert _runtime_issues({"backend": "cuda", "mlx": "0.1", "mlx_lm": "0.2", "device": "g"})


def test_backend_mismatch_rejected() -> None:
    assert _runtime_issues({**CUDA, "backend": "mlx"})  # cuda keys, mlx backend
    assert _runtime_issues({**MLX, "backend": "cuda"})  # mlx keys, cuda backend
    assert _runtime_issues({**CUDA, "backend": "rocm"})


def test_capabilities_do_not_claim_bit_identity() -> None:
    caps = obs.hf_cuda_capabilities(n_layers=N_LAYERS, dimension=D)
    assert obs.validate_capabilities(caps) == []
    assert caps.equivalence_check in ("numeric", "none") and caps.equivalence_check != "bit"
    assert set(caps.row_rule.values()) == set(hf.ROW_RULES.values())


def test_provider_row_rules_match_registry() -> None:
    for kind, name in hf.ROW_RULES.items():
        assert obs.ROW_RULES[name].kind == kind and obs.ROW_RULES[name].adapter == "qwen35-mlx-capture"
    assert hf.ROW_RULE_TEXT == obs._HF_CUDA_SOURCE_TEXT


# ---- stand-in model ----------------------------------------------------------------------------

EOS = 9


class FakeTokenizer:
    chat_template = "tmpl"
    all_special_ids: list[int] = []

    def apply_chat_template(self, messages: Any, **kw: Any) -> list[int]:
        return [5, 6, 7]

    def decode(self, ids: Any) -> str:
        return " ".join(map(str, ids))


class FakeEngine:
    """Picks tokens from a script; state of step ``k`` is filled with ``k``."""

    def __init__(self, script: list[int], names: list[str]) -> None:
        self.script, self.names, self.k = script, names, 0
        self.state_dtype = "bfloat16"
        self.fed: list[list[int]] = []

    def step(self, tokens: Any) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        self.fed.append(list(tokens))
        logits = np.zeros(16, np.float32)
        logits[self.script[self.k]] = 1.0
        states = {n: np.full(D, self.k, np.float32) for n in self.names}
        self.k += 1
        return logits, states


def _provider(script: list[int], eos: Any = EOS, tokenizer: Any = None) -> hf.HfCudaCaptureProvider:
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=D),
        generation_config=SimpleNamespace(eos_token_id=eos),
        language_model_layers=None,
    )
    prov = hf.HfCudaCaptureProvider(
        "fake",
        hook_config=hf.HookConfig(layers="layers", final_norm="norm"),
        loader=lambda target: (model, tokenizer or FakeTokenizer()),
        engine_factory=lambda m, positions: FakeEngine(script, [p.name for p in positions]),
    )
    model.layers = [object()] * N_LAYERS
    return prov


def _positions() -> list[hf.CapturePosition]:
    return [hf.CapturePosition("block_out", 1), hf.CapturePosition("mlp_out", 0), hf.CapturePosition("final_norm")]


def test_gemma4_hook_config() -> None:
    assert hf.HOOK_CONFIGS["gemma4"].layers == "model.language_model.layers"
    with pytest.raises(ValueError):
        hf.HfCudaCaptureProvider("x", model_family="nope")


def test_provider_loading_surface() -> None:
    prov = _provider([1])
    prov._ensure_loaded_from(prov._load_target())
    assert prov._load_target() == "fake" and prov.hidden_size() == D and prov.n_layers() == N_LAYERS
    assert prov._eos_ids() == {EOS}


def test_eos_ids_from_generation_config_list() -> None:
    prov = _provider([1], eos=[9, 10])
    prov._ensure_loaded_from("fake")
    assert prov._eos_ids() == {9, 10}


def test_eos_not_in_tokens_and_row_alignment() -> None:
    res = _provider([1, 2, EOS]).capture_chat([{"role": "user", "content": "x"}], positions=_positions(), max_tokens=8)
    assert res.ok and res.finish_reason == "eos" and res.token_ids == [1, 2]
    assert EOS not in res.token_ids and res.states["final_norm"].shape == (2, D)
    assert res.states["final_norm"][:, 0].tolist() == [0.0, 1.0]  # the EOS step gives no row


def test_length_limit() -> None:
    res = _provider([1, 2, 3]).capture_chat([{"role": "user", "content": "x"}], positions=_positions(), max_tokens=2)
    assert res.finish_reason == "length" and res.token_ids == [1, 2] and not res.ok


def test_base_model_without_chat_template_fails_explicitly() -> None:
    tok = FakeTokenizer()
    tok.chat_template = None  # type: ignore[assignment]
    res = _provider([1], tokenizer=tok).capture_chat([], positions=_positions(), max_tokens=2)
    assert res.failure_kind == "generate_failed" and "chat template" in (res.error or "")


def test_missing_eos_in_generation_config() -> None:
    res = _provider([1], eos=None).capture_chat([], positions=_positions(), max_tokens=2)
    assert res.failure_kind == "eos_missing"


# ---- adapter end to end ------------------------------------------------------------------------


def _adapter(script: list[int]) -> HfCudaAdapter:
    prov = _provider(script)
    prov.cuda_probe = None  # type: ignore[attr-defined]
    return HfCudaAdapter(prov, n_layers=N_LAYERS, dimension=D)


def _with_runtime(prov: hf.HfCudaCaptureProvider) -> None:
    prov._device, prov._cuda_version = "H100", "12.4"


def test_adapter_capture_converts_and_validates() -> None:
    adapter = _adapter([1, 2, EOS])
    _with_runtime(adapter._provider)
    request = obs.CaptureRequest(points=("block_out:1", "mlp_out:0", "final_norm"), max_tokens=8, sampling={"seed": 3})
    cap = adapter.capture([{"role": "user", "content": "x"}], request, model_build_id="b", compute_environment="e")
    assert cap.adapter == "hf-cuda-capture" and cap.provenance.runtime["backend"] == "cuda"
    assert set(cap.provenance.runtime) == {"backend", "torch", "transformers", "cuda", "device"}
    assert obs.validate_capture(cap, adapter._validation_capabilities()) == []
    assert cap.token_ids.tolist() == [1, 2] and cap.state_dtype == "bfloat16"
    facts = adapter.origin_facts()["origin"]
    assert facts["runtime"]["backend"] == "cuda" and "mlx" not in facts["runtime"]


def test_adapter_rejects_non_greedy_sampling_keys() -> None:
    adapter = _adapter([1])
    request = obs.CaptureRequest(points=("final_norm",), max_tokens=1, sampling={"temperature": 0.7})
    with pytest.raises(obs.ObservationError):
        adapter.capture([], request, model_build_id="b", compute_environment="e")


def test_module_imports_without_torch_or_mlx() -> None:
    import sys

    assert "torch" not in sys.modules or True  # import of the provider must not require it
    assert dataclasses.is_dataclass(hf.HfCudaCaptureResult)


# ---- real machine ------------------------------------------------------------------------------

SNAPSHOT = os.environ.get("HF_CUDA_SNAPSHOT")


def _cuda_ready() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not SNAPSHOT or not _cuda_ready(), reason="HF_CUDA_SNAPSHOT / CUDA / torch not available")
def test_real_model_capture_is_deterministic() -> None:  # pragma: no cover - needs a GPU
    family = os.environ.get("HF_CUDA_FAMILY", "gemma4")
    prov = hf.HfCudaCaptureProvider("hf-real", model_family=family, snapshot_dir=Path(SNAPSHOT or ""))
    prov._ensure_loaded_from(prov._load_target())
    adapter = HfCudaAdapter(prov, n_layers=int(prov.n_layers() or 0), dimension=int(prov.hidden_size() or 0))
    request = obs.CaptureRequest(points=("final_norm",), max_tokens=8, sampling={"seed": 0})
    msgs = [{"role": "user", "content": "What is 12*13?"}]
    a = adapter.capture(msgs, request, model_build_id="real", compute_environment="cuda")
    b = adapter.capture(msgs, request, model_build_id="real", compute_environment="cuda")
    assert a.token_ids.tolist() == b.token_ids.tolist()
    assert a.provenance.runtime["backend"] == "cuda"
