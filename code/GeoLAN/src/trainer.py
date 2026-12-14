# code/trainer.py
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dataloader import ParquetDataConfig, build_train_dataloader
from losses.kt_cw import KTCWConfig, KTCWLoss
from losses.kt_attn import KTAttnConfig, KTAttnLoss


class DataLoaderBatchSizeWrapper:
    """Wraps a DataLoader to provide a batch_size property for DeepSpeed/Accelerate validation."""
    def __init__(self, dataloader, batch_size):
        self._dataloader = dataloader
        self.batch_size = batch_size
    
    def __iter__(self):
        return iter(self._dataloader)
    
    def __len__(self):
        return len(self._dataloader) if hasattr(self._dataloader, '__len__') else None
    
    def __getattr__(self, name):
        return getattr(self._dataloader, name)


# ----------------------------
# Config
# ----------------------------
@dataclass
class TrainConfig:
    parquet_dir: str
    seq_len: int = 2048
    micro_batch_size: int = 1
    num_workers: int = 2

    seed: int = 0

    model_name_or_path: str = "meta-llama/Llama-2-7b-hf"
    gradient_checkpointing: bool = True
    attn_implementation: str = "sdpa"
    force_eager_all: bool = False

    # Use "bf16" or "fp16" to reduce memory (recommended on modern GPUs).
    # You can also set this via accelerate config; this flag is optional.
    mixed_precision: str = "no"  # "no" | "fp16" | "bf16"

    # baseline | control | geolan
    objective: str = "baseline"

    lr: float = 2e-5
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    max_grad_norm: float = 1.0

    # IMPORTANT: max_steps is OPTIMIZER UPDATES (not micro-batches)
    max_steps: int = 10_000
    warmup_steps: int = 200
    grad_accum_steps: int = 8
    log_every: int = 20
    save_every: int = 1_000
    keep_checkpoints: int = 3

    # GeoLAN weights (used only when objective=geolan)
    lambda1: float = 0.0
    lambda2: float = 0.0
    lambda_warmup_steps: int = 1_000

    # Loss knobs
    kt_layers: str = "all"  # "all" | "last4" | "1,4,8"
    ktcw_mode: str = "stochastic"  # "stochastic" | "gram"
    ktcw_token_sample_size: int = 4096
    ktcw_num_probes: int = 64
    ktcw_phi: str = "square"
    ktcw_allow_duplicate_tokens: bool = True
    ktcw_probe_seed: int = 0

    ktattn_token_sample_size: int = 64

    output_dir: str = "runs/geolan_run"
    resume_from: Optional[str] = None
    auto_resume: bool = False


# ----------------------------
# Helpers
# ----------------------------
def _save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def _maybe_load_trainer_state(output_dir: Path) -> Dict[str, Any]:
    state_path = output_dir / "trainer_state.json"
    if state_path.exists():
        with open(state_path, "r") as f:
            return json.load(f)
    return {"global_step": 0, "tokens_seen": 0}


def _find_latest_checkpoint(output_dir: Path) -> Optional[str]:
    """Find the latest checkpoint directory in output_dir."""
    if not output_dir.exists():
        return None
    
    # Look for checkpoint directories created by accelerator.save_state()
    # They follow the pattern: checkpoint_<iteration>
    checkpoint_dirs = []
    for item in output_dir.iterdir():
        if item.is_dir() and item.name.startswith("checkpoint_"):
            try:
                # Extract iteration number from checkpoint name
                iteration = int(item.name.split("_")[-1])
                checkpoint_dirs.append((iteration, item))
            except (ValueError, IndexError):
                continue
    
    if not checkpoint_dirs:
        return None
    
    # Return the checkpoint with the highest iteration number
    checkpoint_dirs.sort(key=lambda x: x[0], reverse=True)
    latest_checkpoint = checkpoint_dirs[0][1]
    return str(latest_checkpoint)


def _parse_layer_spec(layer_spec: str, num_layers: int) -> List[int]:
    s = layer_spec.strip().lower()
    if s == "all":
        return list(range(num_layers))
    if s == "last4":
        return list(range(max(0, num_layers - 4), num_layers))
    parts = [p.strip() for p in s.split(",") if p.strip()]
    out: List[int] = []
    for p in parts:
        k = int(p)
        if not (1 <= k <= num_layers):
            raise ValueError(f"Layer {k} out of range [1, {num_layers}]")
        out.append(k - 1)
    return out


def _lambda_schedule(full_lambda: float, step: int, warmup_steps: int) -> float:
    if full_lambda <= 0:
        return 0.0
    if warmup_steps <= 0:
        return float(full_lambda)
    scale = min(1.0, float(step) / float(warmup_steps))
    return float(full_lambda) * scale


def _setup_logging(out_dir: Path, rank: int) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("geolan.train")
    logger.setLevel(logging.INFO)

    # avoid duplicate handlers on re-import
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | rank=%(rank)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # per-rank file log
    fh = logging.FileHandler(out_dir / f"train_rank{rank}.log")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # console log (rank0 INFO; others WARNING)
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    class _RankFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            record.rank = rank
            return True

    logger.addFilter(_RankFilter())
    return logger


def _get_decoder_layers(unwrapped_model):
    """
    Locate decoder layers in various model architectures.
    Supports: LLaMA, Qwen, Gemma (text-only and multi-modal), GPT-2, etc.
    """
    model_type = getattr(unwrapped_model.config, "model_type", None)
    
    # Gemma3ForConditionalGeneration (multi-modal 4B, 12B, 27B): 
    # Check this FIRST because these models may have a .model attr but layers are in language_model
    if hasattr(unwrapped_model, "language_model"):
        lm = unwrapped_model.language_model
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model.layers
        # Some versions might have layers directly on language_model
        if hasattr(lm, "layers"):
            return lm.layers
    
    # LLaMA/LlamaForCausalLM, Qwen, Gemma3ForCausalLM (1B): unwrapped_model.model.layers
    if hasattr(unwrapped_model, "model") and hasattr(unwrapped_model.model, "layers"):
        return unwrapped_model.model.layers
    
    # GPT-2 style fallback: transformer.h
    if hasattr(unwrapped_model, "transformer") and hasattr(unwrapped_model.transformer, "h"):
        return unwrapped_model.transformer.h
    
    # Debug: print model structure to help diagnose unsupported architectures
    import sys
    print(f"DEBUG: Model type={model_type}, class={type(unwrapped_model).__name__}", file=sys.stderr)
    print(f"DEBUG: Top-level attributes: {[attr for attr in dir(unwrapped_model) if not attr.startswith('_')]}", file=sys.stderr)
    if hasattr(unwrapped_model, "model"):
        print(f"DEBUG: unwrapped_model.model type: {type(unwrapped_model.model).__name__}", file=sys.stderr)
        if unwrapped_model.model is not None:
            print(f"DEBUG: unwrapped_model.model attributes: {[attr for attr in dir(unwrapped_model.model) if not attr.startswith('_')]}", file=sys.stderr)
    if hasattr(unwrapped_model, "language_model"):
        lm = unwrapped_model.language_model
        print(f"DEBUG: unwrapped_model.language_model type: {type(lm).__name__}", file=sys.stderr)
        if lm is not None:
            print(f"DEBUG: language_model attributes: {[attr for attr in dir(lm) if not attr.startswith('_')]}", file=sys.stderr)

    raise RuntimeError(f"Unsupported model structure (type={model_type}, class={type(unwrapped_model).__name__}): cannot locate decoder layers.")


def _get_hidden_size(unwrapped_model):
    """
    Get hidden_size from various model architectures.
    Supports: LLaMA, Qwen, Gemma (text-only and multi-modal), GPT-2, etc.
    """
    model_type = getattr(unwrapped_model.config, "model_type", None)
    
    # Standard approach: model.config.hidden_size (LLaMA, Qwen, Gemma3ForCausalLM)
    if hasattr(unwrapped_model.config, "hidden_size"):
        return unwrapped_model.config.hidden_size
    
    # Gemma3ForConditionalGeneration (multi-modal): check text_config.hidden_size
    if model_type == "gemma3":
        if hasattr(unwrapped_model.config, "text_config"):
            text_cfg = unwrapped_model.config.text_config
            if isinstance(text_cfg, dict):
                return text_cfg.get("hidden_size")
            elif hasattr(text_cfg, "hidden_size"):
                return text_cfg.hidden_size
    
    return None


# ----------------------------
# Argparse
# ----------------------------
def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()

    p.add_argument("--parquet_dir", type=str, required=True)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--micro_batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=2)

    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--attn_implementation", type=str, default="sdpa")
    p.add_argument("--force_eager_all", action="store_true")

    p.add_argument("--mixed_precision", type=str, default="no", choices=["no", "fp16", "bf16"])

    p.add_argument("--objective", type=str, default="baseline", choices=["baseline", "control", "geolan"])

    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    p.add_argument("--max_steps", type=int, default=10_000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--keep_checkpoints", type=int, default=3)

    p.add_argument("--lambda1", type=float, default=0.0)
    p.add_argument("--lambda2", type=float, default=0.0)
    p.add_argument("--lambda_warmup_steps", type=int, default=1000)

    p.add_argument("--kt_layers", type=str, default="all")

    p.add_argument("--ktcw_mode", type=str, default="stochastic", choices=["stochastic", "gram"])
    p.add_argument("--ktcw_token_sample_size", type=int, default=4096)
    p.add_argument("--ktcw_num_probes", type=int, default=64)
    p.add_argument("--ktcw_phi", type=str, default="square", choices=["square", "abs", "identity"])
    p.add_argument("--ktcw_allow_duplicate_tokens", action="store_true")
    p.add_argument("--ktcw_probe_seed", type=int, default=0)

    p.add_argument("--ktattn_token_sample_size", type=int, default=64)

    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--auto_resume", action="store_true", help="Automatically resume from latest checkpoint if available")

    a = p.parse_args()

    return TrainConfig(
        parquet_dir=a.parquet_dir,
        seq_len=a.seq_len,
        micro_batch_size=a.micro_batch_size,
        num_workers=a.num_workers,
        seed=a.seed,
        model_name_or_path=a.model_name_or_path,
        gradient_checkpointing=a.gradient_checkpointing,
        attn_implementation=a.attn_implementation,
        force_eager_all=a.force_eager_all,
        mixed_precision=a.mixed_precision,
        objective=a.objective,
        lr=a.lr,
        weight_decay=a.weight_decay,
        max_grad_norm=a.max_grad_norm,
        max_steps=a.max_steps,
        warmup_steps=a.warmup_steps,
        grad_accum_steps=a.grad_accum_steps,
        log_every=a.log_every,
        save_every=a.save_every,
        keep_checkpoints=a.keep_checkpoints,
        lambda1=a.lambda1,
        lambda2=a.lambda2,
        lambda_warmup_steps=a.lambda_warmup_steps,
        kt_layers=a.kt_layers,
        ktcw_mode=a.ktcw_mode,
        ktcw_token_sample_size=a.ktcw_token_sample_size,
        ktcw_num_probes=a.ktcw_num_probes,
        ktcw_phi=a.ktcw_phi,
        ktcw_allow_duplicate_tokens=a.ktcw_allow_duplicate_tokens,
        ktcw_probe_seed=a.ktcw_probe_seed,
        ktattn_token_sample_size=a.ktattn_token_sample_size,
        output_dir=a.output_dir,
        resume_from=a.resume_from,
        auto_resume=a.auto_resume,
    )


# ----------------------------
# Main
# ----------------------------
def main():
    cfg = parse_args()
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    project_config = ProjectConfiguration(
        project_dir=str(out_dir),
        automatic_checkpoint_naming=True,
        total_limit=cfg.keep_checkpoints,
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.grad_accum_steps,
        mixed_precision=(None if cfg.mixed_precision == "no" else cfg.mixed_precision),
        project_config=project_config,
    )

    # Fix DeepSpeed config validation: set train_micro_batch_size_per_gpu if using DeepSpeed
    if accelerator.distributed_type.name == "DEEPSPEED":
        if accelerator.state.deepspeed_plugin is not None:
            accelerator.state.deepspeed_plugin.deepspeed_config['train_micro_batch_size_per_gpu'] = cfg.micro_batch_size

    logger = _setup_logging(out_dir, rank=accelerator.process_index)

    set_seed(cfg.seed)

    # Baseline/control are CE-only by definition
    if cfg.objective != "geolan":
        cfg.lambda1 = 0.0
        cfg.lambda2 = 0.0

    # Attention backend selection
    attn_impl = "eager" if cfg.force_eager_all else cfg.attn_implementation

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if accelerator.is_main_process:
        _save_json(out_dir / "train_config.json", asdict(cfg))
        _save_json(out_dir / "resolved_runtime.json", {"attn_implementation": attn_impl})

    logger.info(
        f"Init | objective={cfg.objective} | attn_impl={attn_impl} | "
        f"rank={accelerator.process_index}/{accelerator.num_processes} | mp={cfg.mixed_precision}"
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_config = AutoConfig.from_pretrained(cfg.model_name_or_path)

    # Determine dtype based on mixed precision setting
    model_dtype = None
    if cfg.mixed_precision == "bf16":
        model_dtype = torch.bfloat16
    elif cfg.mixed_precision == "fp16":
        model_dtype = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name_or_path,
        config=model_config,
        attn_implementation=attn_impl,
        torch_dtype=model_dtype,  # Correct parameter name
        low_cpu_mem_usage=True,
    )

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    # For multi-modal models (Gemma3ForConditionalGeneration), freeze unused components
    # to reduce memory usage and avoid DDP gradient sync issues
    frozen_count = 0
    for name, param in model.named_parameters():
        if "vision_tower" in name or "multi_modal_projector" in name:
            param.requires_grad = False
            frozen_count += 1
    if frozen_count > 0:
        logger.info(f"Frozen {frozen_count} unused vision/projector parameter groups")

    # Data
    data_cfg = ParquetDataConfig(
        parquet_dir=cfg.parquet_dir,
        seq_len=cfg.seq_len,
        micro_batch_size=cfg.micro_batch_size,
        shuffle_files=True,
        seed=cfg.seed,
        repeat=True,
        drop_last=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
    )
    train_dl, _ = build_train_dataloader(
        cfg=data_cfg,
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
    )

    # Optimizer / schedule
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=cfg.betas,
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )

    # NOTE: Do NOT pass lr_scheduler to accelerator.prepare() because it can 
    # incorrectly scale the scheduler steps based on num_processes, causing 
    # the LR to cycle multiple times instead of doing a single cosine decay.
    # We handle the scheduler manually instead.
    # Wrap the DataLoader to provide a batch_size property for DeepSpeed validation,
    # since our IterableDataset yields pre-batched samples and uses batch_size=None.
    train_dl_wrapped = DataLoaderBatchSizeWrapper(train_dl, batch_size=cfg.micro_batch_size)
    model, optimizer, train_dl = accelerator.prepare(
        model, optimizer, train_dl_wrapped
    )

    # Create scheduler AFTER optimizer is prepared (optimizer may be wrapped)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=cfg.warmup_steps,
        num_training_steps=cfg.max_steps,  # optimizer updates (global steps)
    )

    # GeoLAN losses
    ktcw: Optional[KTCWLoss] = None
    ktattn: Optional[KTAttnLoss] = None
    kt_layers: Optional[List[int]] = None

    raw_model = accelerator.unwrap_model(model)
    layers = _get_decoder_layers(raw_model)
    num_layers = len(layers)

    if cfg.objective == "geolan":
        hidden_size = _get_hidden_size(raw_model)
        if hidden_size is None:
            raise ValueError("hidden_size not found in model.config; required for GeoLAN losses.")

        kt_layers = _parse_layer_spec(cfg.kt_layers, num_layers)

        ktcw_cfg = KTCWConfig(
            mode=cfg.ktcw_mode,
            token_sample_size=cfg.ktcw_token_sample_size,
            num_probes=cfg.ktcw_num_probes,
            phi=cfg.ktcw_phi,
            allow_duplicate_tokens=cfg.ktcw_allow_duplicate_tokens,
            probe_seed=(cfg.ktcw_probe_seed + cfg.seed * 1000 + accelerator.process_index),
        )
        ktcw = KTCWLoss(hidden_size=hidden_size, cfg=ktcw_cfg).to(accelerator.device)

        ktattn_cfg = KTAttnConfig(
            token_sample_size=cfg.ktattn_token_sample_size,
            seed=(cfg.seed * 1000 + accelerator.process_index),
            mode="qk_sample",  # OOM-safe mode (no full [T,T] attention matrices)
        )
        ktattn = KTAttnLoss(cfg=ktattn_cfg).to(accelerator.device)

    # Resume: Reorder to detect checkpoint BEFORE loading trainer state
    # Auto-detect latest checkpoint if auto_resume is enabled
    if cfg.auto_resume and cfg.resume_from is None:
        latest_checkpoint = _find_latest_checkpoint(out_dir)
        if latest_checkpoint is not None:
            cfg.resume_from = latest_checkpoint
            logger.info(f"Auto-detected latest checkpoint: {cfg.resume_from}")

    # Load accelerator state if resuming
    if cfg.resume_from is not None:
        logger.info(f"Loading accelerator state from: {cfg.resume_from}")
        accelerator.load_state(cfg.resume_from)

    # Now load trainer state (after checkpoint load if applicable)
    trainer_state = _maybe_load_trainer_state(out_dir)
    global_step = int(trainer_state.get("global_step", 0))  # optimizer updates
    tokens_seen = int(trainer_state.get("tokens_seen", 0))

    # Resume: Scheduler handling
    # When we resume, accelerator.load_state() loads the optimizer state (including momentum)
    # but the scheduler's step counter is NOT preserved in optimizer state.
    # We need to advance it to match the global_step we resumed from.
    if global_step > 0:
        logger.info(f"Resume: Advancing scheduler from step 0 to step {global_step}")
        for _ in range(global_step):
            lr_scheduler.step()
        logger.info(f"Resume: Scheduler advanced. Current LR: {lr_scheduler.get_last_lr()[0]:.2e}")
        
        # Update the internal save iteration counter to avoid checkpoint conflicts
        if cfg.save_every > 0:
            num_completed_saves = global_step // cfg.save_every
            accelerator.project_configuration.save_iteration = num_completed_saves
            logger.info(f"Resume: Set save_iteration to {num_completed_saves} (from global_step={global_step})")

    logger.info(f"Start | global_step={global_step} (optimizer updates)")

    # Train
    model.train()
    t0 = time.time()
    running = {"total": 0.0, "ce": 0.0, "ktcw": 0.0, "ktattn": 0.0}
    running_n = 0

    while global_step < cfg.max_steps:
        for batch in train_dl:
            if global_step >= cfg.max_steps:
                break

            # Move batch to device (required for DeepSpeed ZeRO-3)
            batch = {k: v.to(accelerator.device) for k, v in batch.items()}

            # schedule lambdas over optimizer-update steps
            lam1 = _lambda_schedule(cfg.lambda1, global_step, cfg.lambda_warmup_steps)
            lam2 = _lambda_schedule(cfg.lambda2, global_step, cfg.lambda_warmup_steps)

            with accelerator.accumulate(model):
                # For GeoLAN, we need hidden states (KT-CW uses layer outputs; KT-Attn uses layer inputs).
                need_hs = (cfg.objective == "geolan")

                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    output_hidden_states=need_hs,
                    output_attentions=False,  # never request full attention matrices
                    use_cache=False,
                )

                ce_loss = outputs.loss
                total_loss = ce_loss

                ktcw_loss_val = ce_loss.new_tensor(0.0)
                ktattn_loss_val = ce_loss.new_tensor(0.0)

                if cfg.objective == "geolan":
                    assert ktcw is not None and ktattn is not None and kt_layers is not None
                    hs = outputs.hidden_states
                    if hs is None:
                        raise RuntimeError("GeoLAN requires output_hidden_states=True, but hidden_states is None.")

                    # KT-CW (use layer outputs hs[li+1])
                    if lam1 > 0:
                        per = [
                            ktcw(hs[li + 1], batch["attention_mask"], input_ids=batch["input_ids"])
                            for li in kt_layers
                        ]
                        ktcw_loss_val = torch.stack(per).mean()
                        total_loss = total_loss + lam1 * ktcw_loss_val

                    # KT-Attn (use layer inputs hs[li] + layer module to compute Q,K sampled attention submatrix)
                    # Computes spectral entropy loss on sampled attention submatrices to encourage
                    # diverse attention patterns and prevent attention collapse.
                    if lam2 > 0:
                        per = []
                        for li in kt_layers:
                            loss_val = ktattn.from_hidden(
                                layer_module=layers[li],
                                hidden_states_in=hs[li].detach(),  # Detach to avoid DDP "variable marked ready twice" error
                                attention_mask=batch["attention_mask"],
                            )
                            per.append(loss_val)
                        ktattn_loss_val = torch.stack(per).mean()
                        total_loss = total_loss + lam2 * ktattn_loss_val

                accelerator.backward(total_loss)

                # Only step optimizer/scheduler when gradients are synchronized (proper grad accumulation)
                if accelerator.sync_gradients:
                    if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                        accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)

                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            # token accounting (sum across ranks for logging)
            tok_local = torch.tensor(int(batch["input_ids"].numel()), device=accelerator.device)
            tok_all = int(accelerator.gather_for_metrics(tok_local).sum().item())
            tokens_seen += tok_all

            # Only count optimizer step when grads were synchronized
            if accelerator.sync_gradients:
                global_step += 1

                tot = accelerator.gather_for_metrics(total_loss.detach()).mean().item()
                ce = accelerator.gather_for_metrics(ce_loss.detach()).mean().item()
                k1 = accelerator.gather_for_metrics(ktcw_loss_val.detach()).mean().item()
                k2 = accelerator.gather_for_metrics(ktattn_loss_val.detach()).mean().item()

                running["total"] += tot
                running["ce"] += ce
                running["ktcw"] += k1
                running["ktattn"] += k2
                running_n += 1

                if accelerator.is_main_process and (global_step % cfg.log_every == 0):
                    dt = max(time.time() - t0, 1e-6)
                    lr = lr_scheduler.get_last_lr()[0]
                    logger.info(
                        f"step {global_step:>8d}/{cfg.max_steps} | "
                        f"loss {running['total']/running_n:.4f} "
                        f"(ce {running['ce']/running_n:.4f}, ktcw {running['ktcw']/running_n:.4f}, ktattn {running['ktattn']/running_n:.4f}) | "
                        f"lam1 {lam1:.3g} lam2 {lam2:.3g} | lr {lr:.2e} | "
                        f"tokens {tokens_seen} | tok/s {tokens_seen/dt:.0f}"
                    )
                    running = {"total": 0.0, "ce": 0.0, "ktcw": 0.0, "ktattn": 0.0}
                    running_n = 0

                if global_step % cfg.save_every == 0:
                    # Run save_state on all ranks to satisfy internal barriers.
                    accelerator.save_state()

                    if accelerator.is_main_process:
                        _save_json(
                            out_dir / "trainer_state.json",
                            {"global_step": global_step, "tokens_seen": tokens_seen},
                        )

                        unwrapped = accelerator.unwrap_model(model)
                        ck = out_dir / f"hf_checkpoint_step_{global_step}"
                        ck.mkdir(parents=True, exist_ok=True)
                        unwrapped.save_pretrained(ck, save_function=accelerator.save)
                        tokenizer.save_pretrained(ck)

                    accelerator.wait_for_everyone()

    # Only save final accelerator state if we ended mid-interval (not right at a save_every checkpoint)
    # If we saved at this step during training, we already have the state saved, so skip redundant save
    if cfg.save_every > 0:
        should_save = (global_step % cfg.save_every) != 0 or global_step == 0
    else:
        should_save = global_step > 0
    
    if should_save:
        accelerator.save_state()

    if accelerator.is_main_process:
        _save_json(out_dir / "trainer_state.json", {"global_step": global_step, "tokens_seen": tokens_seen})
        unwrapped = accelerator.unwrap_model(model)
        final_dir = out_dir / "hf_final"
        final_dir.mkdir(parents=True, exist_ok=True)
        unwrapped.save_pretrained(final_dir, save_function=accelerator.save)
        tokenizer.save_pretrained(final_dir)

    accelerator.wait_for_everyone()

    logger.info("Training complete.")

    # Clean up distributed process group
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
