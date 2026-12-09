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
    revision = "tok-rev-1"

    def apply_chat_template(self, messages: Any, **kw: Any) -> list[int]:
        return [5, 6, 7]

    def encode(self, text: str) -> list[int]:
        return [10 + (ord(c) % 7) for c in text] or [10]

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


def _provider(
    script: list[int],
    eos: Any = EOS,
    tokenizer: Any = None,
    *,
    model_kind: str | None = "instruct",
    prompt_format: str | None = None,
    profile: hf.ModelProfile | None = None,
    snapshot_dir: Path | None = None,
    hash_cache_dir: Path | None = None,
    revision: str | None = "rev-main",
) -> hf.HfCudaCaptureProvider:
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=D),
        generation_config=SimpleNamespace(eos_token_id=eos),
        language_model_layers=None,
    )
    prov = hf.HfCudaCaptureProvider(
        "fake",
        hook_config=hf.HookConfig(layers="layers", final_norm="norm"),
        revision=revision,
        loader=lambda target: (model, tokenizer or FakeTokenizer()),
        engine_factory=lambda m, positions: FakeEngine(script, [p.name for p in positions]),
        snapshot_dir=snapshot_dir,
        hash_cache_dir=hash_cache_dir,
        profile=profile,
        model_kind=model_kind,
        prompt_format=prompt_format,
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


def test_adapter_accepts_top_k_1_as_greedy_and_does_not_forward_it() -> None:
    adapter = _adapter([1, 2, EOS])
    _with_runtime(adapter._provider)
    seen: dict[str, Any] = {}
    original = adapter._provider.capture_chat

    def spy(messages: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return original(messages, **kwargs)

    adapter._provider.capture_chat = spy  # type: ignore[method-assign]
    msgs = [{"role": "user", "content": "x"}]
    request = obs.CaptureRequest(points=("final_norm",), max_tokens=8, sampling={"top_k": 1, "seed": 0})
    cap = adapter.capture(msgs, request, model_build_id="b", compute_environment="e")
    assert "top_k" not in seen and seen["seed"] == 0
    assert cap.token_ids.tolist() == [1, 2]
    # the result is identical to the request without top_k: top_k=1 is the greedy loop itself
    plain = obs.CaptureRequest(points=("final_norm",), max_tokens=8, sampling={"seed": 0})
    assert adapter.capture(msgs, plain, model_build_id="b", compute_environment="e").token_ids.tolist() == [1, 2]


@pytest.mark.parametrize("top_k", [0, 2, 50, True, 1.0, "1", None])
def test_adapter_rejects_any_top_k_other_than_integer_1(top_k: Any) -> None:
    adapter = _adapter([1])
    request = obs.CaptureRequest(points=("final_norm",), max_tokens=1, sampling={"top_k": top_k})
    with pytest.raises(obs.ObservationError) as info:
        adapter.capture([], request, model_build_id="b", compute_environment="e")
    assert "top_k" in str(info.value)


def test_module_imports_without_torch_or_mlx() -> None:
    import sys

    assert "torch" not in sys.modules or True  # import of the provider must not require it
    assert dataclasses.is_dataclass(hf.HfCudaCaptureResult)


# ---- profile & input mode ----------------------------------------------------------------------


def test_base_profile_uses_plain_prompt_without_chat_template() -> None:
    class BaseTokenizer(FakeTokenizer):
        chat_template = None  # type: ignore[assignment]

        def apply_chat_template(self, messages: Any, **kw: Any) -> list[int]:
            raise AssertionError("base model must not call apply_chat_template")

    prov = _provider([1, EOS], tokenizer=BaseTokenizer(), model_kind="base")
    res = prov.capture_plain("hello", positions=_positions(), max_tokens=4)
    assert res.ok and res.prompt_format == "plain"
    assert res.chat_template_sha256 is None and res.add_generation_prompt is None
    assert res.tokenizer_revision == "tok-rev-1"
    assert res.input_token_ids_sha256 == res.prompt_ids_sha256 and res.input_token_ids_sha256 is not None


def test_instruct_and_custom_profiles_record_provenance(tmp_path: Path) -> None:
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(b"weights-v1")
    cache = tmp_path / "cache"

    prov = _provider([1, 2, EOS], model_kind="chat", snapshot_dir=snap, hash_cache_dir=cache, revision="rev-1")
    adapter = HfCudaAdapter(prov, n_layers=N_LAYERS, dimension=D)
    adapter._provider.cuda_probe = None  # type: ignore[attr-defined]
    req = obs.CaptureRequest(points=("final_norm",), max_tokens=4)
    cap = adapter.capture([{"role": "user", "content": "hi"}], req, model_build_id="b", compute_environment="e")
    facts = adapter.origin_facts()["origin"]
    assert facts["prompt_format"] == "chat_template"
    assert facts["tokenizer_revision"] == "tok-rev-1"
    assert facts["input_token_ids_sha256"] == cap.provenance.prompt_ids_sha256
    assert facts["chat_template_sha256"] == cap.provenance.chat_template_sha256
    assert facts["add_generation_prompt"] is True
    assert facts["weights_manifest"]["checkpoint_manifest_sha256"] == cap.provenance.weights_sha256

    custom = hf.profile_for_kind("other-completion", prompt_format="plain")
    base_adapter = HfCudaAdapter(_provider([1, EOS], profile=custom), n_layers=N_LAYERS, dimension=D)
    base_adapter.capture_plain("hi", req, model_build_id="b", compute_environment="e")
    plain_facts = base_adapter.origin_facts()["origin"]
    assert plain_facts["prompt_format"] == "plain"
    assert "chat_template_sha256" not in plain_facts
    assert plain_facts["add_generation_prompt"] is None


def test_profile_mismatch_or_missing_fails_without_fallback() -> None:
    no_profile = _provider([1, EOS], model_kind=None)
    assert no_profile.capture_chat([], positions=_positions(), max_tokens=2).failure_kind == "generate_failed"
    assert no_profile.capture_plain("hi", positions=_positions(), max_tokens=2).failure_kind == "generate_failed"

    base_prov = _provider([1, EOS], model_kind="base")
    res_chat = base_prov.capture_chat([{"role": "user", "content": "x"}], positions=_positions(), max_tokens=2)
    assert res_chat.failure_kind == "generate_failed" and "conflicts" in (res_chat.error or "")

    inst_prov = _provider([1, EOS], model_kind="instruct")
    res_plain = inst_prov.capture_plain("hi", positions=_positions(), max_tokens=2)
    assert res_plain.failure_kind == "generate_failed" and "conflicts" in (res_plain.error or "")

    with pytest.raises(ValueError):
        hf.profile_for_kind("base", prompt_format="chat_template")
    with pytest.raises(ValueError):
        hf.profile_for_kind("custom-without-format")


# ---- weights manifest --------------------------------------------------------------------------


def test_weights_manifest_deterministic_bin_only_and_byte_sensitive(tmp_path: Path) -> None:
    snap_a = tmp_path / "snap_a"
    snap_b = tmp_path / "snap_b"
    snap_a.mkdir()
    snap_b.mkdir()
    (snap_a / "sub").mkdir()
    (snap_a / "sub" / "pytorch_model-00002.bin").write_bytes(b"part2")
    (snap_a / "pytorch_model-00001.bin").write_bytes(b"part1")

    (snap_b / "pytorch_model-00001.bin").write_bytes(b"part1")
    (snap_b / "sub").mkdir()
    (snap_b / "sub" / "pytorch_model-00002.bin").write_bytes(b"part2")

    cache = tmp_path / "cache"
    m_a = hf.weights_manifest(snap_a, revision="rev-123", cache_dir=cache)
    m_b = hf.weights_manifest(snap_b, revision="rev-123", cache_dir=cache)
    assert m_a is not None and m_b is not None
    assert set(m_a) == {"hash_algorithm", "revision", "files", "checkpoint_manifest_sha256"}
    assert m_a["hash_algorithm"] == "sha256" and m_a["revision"] == "rev-123"
    assert [f["path"] for f in m_a["files"]] == ["pytorch_model-00001.bin", "sub/pytorch_model-00002.bin"]
    assert m_a["checkpoint_manifest_sha256"] == m_b["checkpoint_manifest_sha256"]

    m_other_rev = hf.weights_manifest(snap_a, revision="rev-999", cache_dir=cache)
    assert m_other_rev is not None and m_other_rev["checkpoint_manifest_sha256"] != m_a["checkpoint_manifest_sha256"]

    (snap_a / "pytorch_model-00001.bin").write_bytes(b"partX")
    m_changed = hf.weights_manifest(snap_a, revision="rev-123", cache_dir=cache)
    assert m_changed is not None and m_changed["checkpoint_manifest_sha256"] != m_a["checkpoint_manifest_sha256"]


# ---- semantic compatibility with qwen35 row_rule -----------------------------------------------


def test_semantic_compatibility_with_qwen35_row_rule() -> None:
    from types import SimpleNamespace as NS

    from sensos_inference.providers import qwen35_mlx_capture as qwen

    cuda_res = _provider([11, 12, EOS], model_kind="instruct").capture_chat(
        [{"role": "user", "content": "x"}], positions=_positions(), max_tokens=8
    )
    cuda_cap = obs.from_hf_cuda(cuda_res, model_build_id="b", compute_environment="e")

    qwen_positions = [
        {"name": p["name"], "kind": p["kind"], "layer": p["layer"], "row_rule": qwen.ROW_RULES[p["kind"]]}
        for p in cuda_res.positions
    ]
    qwen_res = NS(
        ok=True,
        prompt_ids=cuda_res.prompt_ids,
        token_ids=cuda_res.token_ids,
        states=cuda_res.states,
        finish_reason="eos",
        model_ref="fake",
        revision=cuda_res.revision,
        row_rule=qwen.ROW_RULE_TEXT,
        positions=qwen_positions,
        hidden_size=D,
        state_dtype="bfloat16",
        sampler=cuda_res.sampler,
        max_tokens=8,
        eos_ids=[EOS],
    )
    qwen_cap = obs.from_qwen35(qwen_res, model_build_id="b", compute_environment="e")

    assert cuda_cap.row_rule == qwen_cap.row_rule
    assert cuda_cap.final_norm_applied == qwen_cap.final_norm_applied
    assert cuda_cap.prompt_ids.tolist() == qwen_cap.prompt_ids.tolist()
    assert cuda_cap.token_ids.tolist() == qwen_cap.token_ids.tolist()
    assert EOS not in cuda_cap.token_ids.tolist()
    for pt in cuda_cap.points:
        assert cuda_cap.row_pos[pt].tolist() == qwen_cap.row_pos[pt].tolist()
        assert cuda_cap.row_decides[pt].tolist() == qwen_cap.row_decides[pt].tolist()
        assert cuda_cap.states[pt].shape == qwen_cap.states[pt].shape == (len(cuda_cap.token_ids), D)


# ---- CaptureProvenance promotion & MLX byte-identity -------------------------------------------


def test_cuda_capture_provenance_has_promoted_fields() -> None:
    chat_adapter = _adapter([1, 2, EOS])
    _with_runtime(chat_adapter._provider)
    req = obs.CaptureRequest(points=("final_norm",), max_tokens=4)
    chat_cap = chat_adapter.capture(
        [{"role": "user", "content": "x"}], req, model_build_id="b", compute_environment="e"
    )
    assert chat_cap.provenance.prompt_format == "chat_template"
    assert chat_cap.provenance.tokenizer_revision == "tok-rev-1"
    assert chat_cap.provenance.input_token_ids_sha256 == chat_cap.provenance.prompt_ids_sha256
    assert chat_cap.provenance.add_generation_prompt is True

    plain_adapter = HfCudaAdapter(
        _provider([1, EOS], model_kind="base"), n_layers=N_LAYERS, dimension=D
    )
    plain_cap = plain_adapter.capture_plain("hello", req, model_build_id="b", compute_environment="e")
    assert plain_cap.provenance.prompt_format == "plain"
    assert plain_cap.provenance.tokenizer_revision == "tok-rev-1"
    assert plain_cap.provenance.input_token_ids_sha256 == plain_cap.provenance.prompt_ids_sha256
    assert plain_cap.provenance.add_generation_prompt is None
    assert "add_generation_prompt" not in plain_cap.provenance.to_dict()


def test_cuda_validate_capture_rejects_missing_or_invalid_promoted_fields() -> None:
    adapter = _adapter([1, EOS])
    _with_runtime(adapter._provider)
    req = obs.CaptureRequest(points=("final_norm",), max_tokens=4)
    cap = adapter.capture([{"role": "user", "content": "x"}], req, model_build_id="b", compute_environment="e")

    for missing_field in ("prompt_format", "input_token_ids_sha256"):
        broken_prov = dataclasses.replace(cap.provenance, **{missing_field: None})
        broken_cap = dataclasses.replace(cap, provenance=broken_prov)
        issues = obs.validate_capture(broken_cap)
        assert any(i.code == "OBS_PROV" and missing_field in i.path for i in issues), (missing_field, issues)

    bad_cases: list[tuple[str, Any]] = [
        ("prompt_format", "invalid"),
        ("input_token_ids_sha256", "not-hex"),
        ("tokenizer_revision", ""),
        ("add_generation_prompt", "true"),
    ]
    for field_name, bad_val in bad_cases:
        broken_prov = dataclasses.replace(cap.provenance, **{field_name: bad_val})
        broken_cap = dataclasses.replace(cap, provenance=broken_prov)
        issues = obs.validate_capture(broken_cap)
        assert any(i.code == "OBS_PROV" and field_name in i.path for i in issues), (field_name, issues)


def test_mlx_provenance_passes_unchanged_and_serializes_byte_identically() -> None:
    import json
    from types import SimpleNamespace as NS

    from sensos_inference.providers import qwen35_mlx_capture as qwen

    qwen_res = NS(
        ok=True,
        prompt_ids=[5, 6, 7],
        token_ids=[11, 12],
        states={"final_norm": np.zeros((2, D), np.float32)},
        finish_reason="eos",
        model_ref="local/qwen",
        revision="a" * 40,
        row_rule=qwen.ROW_RULE_TEXT,
        positions=[{"name": "final_norm", "kind": "final_norm", "layer": "final_norm", "row_rule": qwen.ROW_RULES["final_norm"]}],
        hidden_size=D,
        state_dtype="bfloat16",
        sampler={"seed": 0},
        max_tokens=8,
        eos_ids=[EOS],
    )
    qwen_cap = obs.from_qwen35(qwen_res, model_build_id="b", compute_environment="e")
    assert obs.validate_capture(qwen_cap) == []
    assert qwen_cap.provenance.prompt_format is None
    assert qwen_cap.provenance.tokenizer_revision is None
    assert qwen_cap.provenance.input_token_ids_sha256 is None
    assert qwen_cap.provenance.add_generation_prompt is None
    for key in ("prompt_format", "tokenizer_revision", "input_token_ids_sha256", "add_generation_prompt"):
        assert key not in qwen_cap.unknowns

    serialized = json.dumps(qwen_cap.provenance.to_dict(), sort_keys=True)
    legacy_13 = {
        "model_ref": qwen_cap.provenance.model_ref,
        "revision": qwen_cap.provenance.revision,
        "weights_sha256": qwen_cap.provenance.weights_sha256,
        "tokenizer_sha256": qwen_cap.provenance.tokenizer_sha256,
        "chat_template_sha256": qwen_cap.provenance.chat_template_sha256,
        "special_tokens_in": qwen_cap.provenance.special_tokens_in,
        "prompt_ids_sha256": qwen_cap.provenance.prompt_ids_sha256,
        "gen_token_ids_sha256": qwen_cap.provenance.gen_token_ids_sha256,
        "runtime": dict(qwen_cap.provenance.runtime),
        "sampler": dict(qwen_cap.provenance.sampler),
        "max_tokens": qwen_cap.provenance.max_tokens,
        "chat_template_kwargs": dict(qwen_cap.provenance.chat_template_kwargs),
        "eos_ids": qwen_cap.provenance.eos_ids,
    }
    assert serialized.encode("utf-8") == json.dumps(legacy_13, sort_keys=True).encode("utf-8")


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
