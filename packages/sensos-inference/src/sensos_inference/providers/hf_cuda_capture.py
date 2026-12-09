"""Hugging Face Transformers (PyTorch) on CUDA: a capture provider that returns hidden states at several
capture positions behind every generated token.

Fixed run conditions: bf16 weights, batch size 1, greedy decoding (argmax of float32 logits), a fixed
seed (``torch.manual_seed``; it does not change a greedy result, it is recorded). Row rule is the
same as the MLX providers': row ``i`` is the last-position state of the step that decided
``token_ids[i]``; row 0 is the state at the last prompt position; the step that decides EOS gives no
row and no token id (EOS is never in ``token_ids``).

Positions (``CapturePosition.kind``) are read with forward hooks, the model's code is not changed:

* ``block_out``  -- output of decoder layer ``L`` (the residual stream after block ``L``);
* ``mlp_out``    -- output of ``layer.<mlp_attr>`` of layer ``L``;
* ``final_norm`` -- output of the final norm module.

Where those modules live differs by model, so it is configured per model (``HookConfig``,
``HOOK_CONFIGS``). Gemma 4: ``model.language_model.layers``.

Neither ``torch`` nor ``transformers`` is imported at module import time (only inside the default
loader and engine), so this module imports on a machine without a GPU or torch.

This is CUDA bf16 arithmetic. It is not bit-identical to the MLX path or to vLLM.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from sensos_inference.inference import EOS_MISSING, GENERATE_FAILED, LENGTH_LIMIT, LOAD_FAILED
from sensos_inference.outcome import outcome as token_outcome
from sensos_inference.providers.llama31_mlx_capture import (
    input_ids_sha256,
    resolve_snapshot,
    snapshot_revision,
    special_tokens_in,
    tokenizer_sha256,
    tokenizer_special_ids,
    weights_sha256,
)

KINDS = ("mlp_out", "block_out", "final_norm")
#: ``row_rule`` names; reuse the existing ``qwen35-mlx-*`` rules (same T = n_gen, EOS-excluded semantics).
ROW_RULES = {
    "mlp_out": "qwen35-mlx-mlp-out/1",
    "block_out": "qwen35-mlx-block-out/1",
    "final_norm": "qwen35-mlx-final-norm/1",
}
ROW_RULE_TEXT = (
    "row i = last-position value at the capture hook in the step that decided token_ids[i]; "
    "row 0 is the state at the last prompt position; the step that decides EOS gives no row and no "
    "token id; the last token id has no row"
)
DEFAULT_SEED = 0


@dataclass(frozen=True)
class HookConfig:
    """Where the hooks go in one model family (dotted attribute paths from the model object)."""

    layers: str
    final_norm: str
    mlp_attr: str = "mlp"


#: Per-model hook configuration. Only ``gemma4`` is from the design decision; the others are the usual
#: Transformers layouts and must be confirmed on a real checkpoint before use (see ``unverified``).
HOOK_CONFIGS: dict[str, HookConfig] = {
    "gemma4": HookConfig(layers="model.language_model.layers", final_norm="model.language_model.norm"),
    "llama": HookConfig(layers="model.layers", final_norm="model.norm"),
    "qwen35": HookConfig(layers="model.language_model.layers", final_norm="model.language_model.norm"),
}
UNVERIFIED_HOOK_CONFIGS = ("llama", "qwen35", "gemma4:final_norm")


def resolve_path(root: Any, dotted: str) -> Any:
    """``getattr`` along a dotted path; ``AttributeError`` names the part that is missing."""
    obj = root
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


@dataclass(frozen=True)
class CapturePosition:
    """Where in the network a state is read. ``layer`` is the 0-based decoder-layer index for
    ``mlp_out`` / ``block_out`` and ``None`` for ``final_norm``."""

    kind: str
    layer: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.kind == "final_norm":
            if self.layer is not None:
                raise ValueError("final_norm has no layer index")
        elif isinstance(self.layer, bool) or not isinstance(self.layer, int) or self.layer < 0:
            raise ValueError(f"{self.kind} needs a layer index >= 0, got {self.layer!r}")

    @property
    def name(self) -> str:
        return "final_norm" if self.kind == "final_norm" else f"L{self.layer}.{self.kind}"

    @property
    def layer_label(self) -> int | str:
        return "final_norm" if self.layer is None else self.layer

    @property
    def row_rule(self) -> str:
        return ROW_RULES[self.kind]


def check_positions(positions: Sequence[CapturePosition], n_layers: int) -> tuple[CapturePosition, ...]:
    out = tuple(positions)
    if not out:
        raise ValueError("at least one capture position is needed")
    names = [p.name for p in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate capture positions: {names}")
    for p in out:
        if p.layer is not None and p.layer >= n_layers:
            raise ValueError(f"{p.name}: the model has {n_layers} layers")
    return out


class Engine(Protocol):
    """What the loop needs. ``step`` feeds tokens (the whole prompt the first time, one token after
    that; the KV cache is the engine's) and returns the next-token logits ``(vocab,)`` float32 and one
    ``(D,)`` float32 state per position name (last position)."""

    def step(self, tokens: Sequence[int]) -> tuple[np.ndarray, dict[str, np.ndarray]]: ...

    @property
    def state_dtype(self) -> str: ...


def run_greedy_capture_loop(
    engine: Engine,
    prompt_ids: Sequence[int],
    eos: set[int],
    max_tokens: int,
    names: Sequence[str],
) -> tuple[list[int], dict[str, list[np.ndarray]], str | None]:
    """``(token_ids, rows per position name, finish)``; ``finish`` is "eos", "length" or ``None``.

    Greedy (first maximum of the logits). The step that picks an EOS id ends the loop and adds neither
    a row nor a token id."""
    if len(prompt_ids) == 0:
        raise ValueError("an empty prompt")
    feed: list[int] = [int(i) for i in prompt_ids]
    ids: list[int] = []
    rows: dict[str, list[np.ndarray]] = {n: [] for n in names}
    for _ in range(max_tokens):
        logits, states = engine.step(feed)
        chosen = int(np.argmax(np.asarray(logits, dtype=np.float32)))
        if chosen in eos:
            return ids, rows, "eos"
        ids.append(chosen)
        for n in names:
            rows[n].append(states[n])
        feed = [chosen]
    return ids, rows, "length" if max_tokens > 0 else None


def _first_tensor(output: Any) -> Any:
    return output[0] if isinstance(output, (tuple, list)) else output


class HfCudaEngine:  # pragma: no cover - needs torch, CUDA and a model
    """``transformers`` binding of ``Engine``: forward hooks, KV cache, batch 1, no grad."""

    def __init__(
        self, model: Any, positions: Sequence[CapturePosition], hooks: HookConfig, seed: int = DEFAULT_SEED
    ) -> None:
        import torch

        self._torch = torch
        self._model = model
        layers = resolve_path(model, hooks.layers)
        self.positions = check_positions(positions, len(layers))
        self._taken: dict[str, Any] = {}
        self._handles: list[Any] = []
        self._past: Any = None
        self._dtype = "unknown"
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        def keep(name: str, take_first: bool) -> Callable[..., None]:
            def hook(_module: Any, _inputs: Any, output: Any) -> None:
                tensor = _first_tensor(output) if take_first else output
                self._taken[name] = tensor[0, -1, :].detach()

            return hook

        for p in self.positions:
            if p.kind == "final_norm":
                module = resolve_path(model, hooks.final_norm)
                self._handles.append(module.register_forward_hook(keep(p.name, False)))
            elif p.kind == "block_out":
                self._handles.append(layers[p.layer].register_forward_hook(keep(p.name, True)))
            else:
                module = getattr(layers[p.layer], hooks.mlp_attr)
                self._handles.append(module.register_forward_hook(keep(p.name, False)))

    @property
    def state_dtype(self) -> str:
        return self._dtype

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def step(self, tokens: Sequence[int]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        torch = self._torch
        self._taken = {}
        device = next(self._model.parameters()).device
        input_ids = torch.tensor([list(tokens)], dtype=torch.long, device=device)
        with torch.no_grad():
            out = self._model(input_ids=input_ids, past_key_values=self._past, use_cache=True)
        self._past = out.past_key_values
        logits = out.logits[0, -1, :].float()
        ordered = [self._taken[p.name] for p in self.positions]
        self._dtype = str(ordered[0].dtype).rsplit(".", 1)[-1]
        return (
            logits.cpu().numpy().reshape(-1),
            {p.name: v.float().cpu().numpy().reshape(-1) for p, v in zip(self.positions, ordered, strict=True)},
        )


@dataclass
class HfCudaCaptureResult:
    """One captured generation. ``states[name]`` is ``[n_gen, hidden_size]`` float32."""

    ok: bool
    text: str
    model_ref: str
    revision: str | None
    hidden_size: int | None = None
    positions: list[dict[str, Any]] = field(default_factory=list)
    prompt_ids: list[int] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    states: dict[str, np.ndarray] = field(default_factory=dict)
    state_dtype: str | None = None
    finish_reason: str | None = None
    failure_kind: str | None = None
    error: str | None = None
    outcome: dict[str, Any] = field(default_factory=dict)
    chat_template_sha256: str | None = None
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    tokenizer_sha256: str | None = None
    special_tokens_in: list[list[int]] | None = None
    prompt_ids_sha256: str | None = None
    weights_sha256: str | None = None
    eos_ids: list[int] = field(default_factory=list)
    torch_version: str | None = None
    transformers_version: str | None = None
    cuda_version: str | None = None
    device: str | None = None
    sampler: dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 0
    load_seconds: float | None = None
    generate_seconds: float | None = None
    row_rule: str = ROW_RULE_TEXT

    def summary(self) -> dict[str, Any]:
        """Everything except the arrays and the id lists, JSON-able."""
        skip = ("states", "prompt_ids", "token_ids")
        out = {k: v for k, v in self.__dict__.items() if k not in skip}
        out["n_in"] = len(self.prompt_ids)
        out["n_gen"] = len(self.token_ids)
        out["states_shapes"] = {k: list(v.shape) for k, v in self.states.items()}
        return out


def _version(package: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(package)
    except Exception:
        return None


def _torch_cuda_facts() -> tuple[str | None, str | None]:  # pragma: no cover - needs torch
    """``(torch.version.cuda, device name of cuda:0)``; ``None`` where unavailable."""
    try:
        import torch

        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        return getattr(torch.version, "cuda", None), name
    except Exception:
        return None, None


class HfCudaCaptureProvider:
    """Loads a causal LM with Transformers in bf16 on CUDA and captures hidden states greedily."""

    name = "hf-cuda-capture"

    def __init__(
        self,
        model_id: str,
        *,
        model_family: str = "gemma4",
        hook_config: HookConfig | None = None,
        revision: str | None = None,
        loader: Callable[[str], tuple[Any, Any]] | None = None,
        engine_factory: Callable[[Any, Sequence[CapturePosition]], Engine] | None = None,
        snapshot_dir: Path | None = None,
        hash_cache_dir: Path | None = None,
    ) -> None:
        if hook_config is None and model_family not in HOOK_CONFIGS:
            raise ValueError(f"no hook configuration for {model_family!r}; known: {sorted(HOOK_CONFIGS)}")
        self.model_id = model_id
        self.revision = revision
        self.hooks = hook_config or HOOK_CONFIGS[model_family]
        self._loader = loader
        self._engine_factory = engine_factory
        self._snapshot_dir = snapshot_dir
        self._hash_cache_dir = hash_cache_dir
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str | None = None
        self._cuda_version: str | None = None
        self._load_seconds: float | None = None
        self._error: str | None = None

    # ---- loading ---------------------------------------------------------------------------
    def _default_loader(self, target: str) -> tuple[Any, Any]:  # pragma: no cover - needs torch, GPU
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(target, revision=self.revision if target == self.model_id else None)
        model = AutoModelForCausalLM.from_pretrained(
            target,
            torch_dtype=torch.bfloat16,
            revision=self.revision if target == self.model_id else None,
        )
        model.to("cuda")
        model.eval()
        return model, tokenizer

    def _load_target(self) -> str:
        return str(self._snapshot_dir) if self._snapshot_dir is not None else self.model_id

    def _ensure_loaded_from(self, target: str) -> None:
        if self._model is not None:
            return
        if self._error is not None:
            raise RuntimeError(self._error)
        t0 = time.perf_counter()
        try:
            self._model, self._tokenizer = (self._loader or self._default_loader)(target)
            cuda, name = _torch_cuda_facts()
            self._cuda_version = cuda
            device = getattr(self._model, "device", None)
            self._device = name or (str(device) if device is not None else None)
        except Exception as exc:
            self._error = f"load failed: {exc}"
            raise RuntimeError(self._error) from exc
        self._load_seconds = time.perf_counter() - t0

    def hidden_size(self) -> int | None:
        """``hidden_size`` from the loaded model's config (text config first); ``None`` if unreadable."""
        config = getattr(self._model, "config", None)
        for owner in (getattr(config, "text_config", None), config):
            value = getattr(owner, "hidden_size", None)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return None

    def n_layers(self) -> int | None:
        try:
            return len(resolve_path(self._model, self.hooks.layers))
        except Exception:
            return None

    def _eos_ids(self) -> set[int]:
        """EOS ids from ``generation_config.eos_token_id`` (int or list). No other source."""
        raw = getattr(getattr(self._model, "generation_config", None), "eos_token_id", None)
        if raw is None:
            return set()
        if isinstance(raw, (list, tuple, set)):
            return {int(i) for i in raw}
        return {int(raw)}

    def chat_template_sha256(self) -> str | None:
        import hashlib

        template = getattr(self._tokenizer, "chat_template", None)
        if not isinstance(template, str):
            return None
        return hashlib.sha256(template.encode("utf-8")).hexdigest()

    # ---- capture ---------------------------------------------------------------------------
    def capture_chat(
        self,
        messages: list[dict[str, str]],
        *,
        positions: Sequence[CapturePosition],
        max_tokens: int = 1024,
        seed: int = DEFAULT_SEED,
        enable_thinking: bool | None = None,
    ) -> HfCudaCaptureResult:
        snapshot = resolve_snapshot(self.model_id, self._snapshot_dir)
        template_kwargs: dict[str, Any] = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        base: dict[str, Any] = {
            "model_ref": self.model_id,
            "revision": self.revision or (snapshot_revision(snapshot) if snapshot else None),
            "sampler": {"kind": "greedy", "seed": seed, "dtype": "bfloat16", "batch_size": 1},
            "max_tokens": max_tokens,
            "chat_template_kwargs": template_kwargs,
            "torch_version": _version("torch"),
            "transformers_version": _version("transformers"),
        }
        try:
            self._ensure_loaded_from(self._load_target())
        except Exception as exc:
            return HfCudaCaptureResult(ok=False, text="", error=str(exc), failure_kind=LOAD_FAILED, **base)
        eos = self._eos_ids()
        base.update(
            device=self._device,
            cuda_version=self._cuda_version,
            load_seconds=self._load_seconds,
            chat_template_sha256=self.chat_template_sha256(),
            tokenizer_sha256=tokenizer_sha256(snapshot) if snapshot else None,
            weights_sha256=weights_sha256(snapshot, self._hash_cache_dir) if snapshot else None,
            eos_ids=sorted(eos),
            hidden_size=self.hidden_size(),
        )
        if not eos:
            return HfCudaCaptureResult(
                ok=False, text="", error="generation_config has no eos_token_id", failure_kind=EOS_MISSING, **base
            )
        engine: Any = None
        try:
            if not isinstance(getattr(self._tokenizer, "chat_template", None), str):
                # A base model has no chat template; nothing is guessed (no fallback prompt format).
                raise ValueError("the tokenizer has no chat template (base model?); use a plain-prompt path")
            prompt = self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, **template_kwargs
            )
            if hasattr(prompt, "keys") and "input_ids" in prompt:  # BatchEncoding
                prompt = prompt["input_ids"]
            prompt_ids = [int(i) for i in prompt]
            base["special_tokens_in"] = special_tokens_in(prompt_ids, tokenizer_special_ids(self._tokenizer))
            base["prompt_ids_sha256"] = input_ids_sha256(prompt_ids)
            used = check_positions(positions, self.n_layers() or 10**9)
            engine = (self._engine_factory or self._default_engine)(self._model, used)
            base["positions"] = [
                {"name": p.name, "kind": p.kind, "layer": p.layer_label, "row_rule": p.row_rule} for p in used
            ]
            t0 = time.perf_counter()
            ids, rows, finish = run_greedy_capture_loop(engine, prompt_ids, eos, max_tokens, [p.name for p in used])
            seconds = time.perf_counter() - t0
        except Exception as exc:
            return HfCudaCaptureResult(ok=False, text="", error=str(exc), failure_kind=GENERATE_FAILED, **base)
        finally:
            close = getattr(engine, "close", None)
            if callable(close):
                close()
        width = base["hidden_size"] or (len(next(iter(rows.values()))[0]) if ids else 0)
        states = {
            name: (np.stack([np.asarray(r, dtype=np.float32) for r in seq]) if seq else np.zeros((0, width), np.float32))
            for name, seq in rows.items()
        }
        kind: str | None = LENGTH_LIMIT if finish == "length" else (EOS_MISSING if finish is None else None)
        return HfCudaCaptureResult(
            ok=finish == "eos",
            text=self._tokenizer.decode(ids) if ids else "",
            prompt_ids=prompt_ids,
            token_ids=ids,
            states=states,
            state_dtype=engine.state_dtype,
            finish_reason=finish,
            failure_kind=kind,
            error=None if kind is None else f"generation ended without EOS ({kind})",
            outcome=token_outcome(ids, finish),
            generate_seconds=seconds,
            **base,
        )

    def _default_engine(self, model: Any, positions: Sequence[CapturePosition]) -> Engine:  # pragma: no cover
        return HfCudaEngine(model, positions, self.hooks)


__all__ = [
    "HOOK_CONFIGS",
    "KINDS",
    "ROW_RULES",
    "ROW_RULE_TEXT",
    "CapturePosition",
    "Engine",
    "HfCudaCaptureProvider",
    "HfCudaCaptureResult",
    "HfCudaEngine",
    "HookConfig",
    "check_positions",
    "resolve_path",
    "run_greedy_capture_loop",
]
