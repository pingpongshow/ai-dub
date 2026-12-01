"""House voices spoken by Fish Audio Drama 3, cloned from each character's designed voice.

Each line can carry a direction: the original line's emotion as an inline tag ([angry]).
Drama 3 (36B, mixture of experts) needs 42 GB with its experts in FP8; on a smaller card the
routed experts of the last `offload_layers` layers stay in pinned RAM and only the 8 experts
each step picks are copied over (32 GB card, 22 of 40 layers: 26.8 GB at peak, a quarter of
real time). No duration control. Output: mono WAV at the codec's sample rate.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("FISH_DRAMA3_CUDA_GRAPH", "0")  # experts fetched per step can't be graph-captured
os.environ.setdefault("TQDM_DISABLE", "1")             # a progress bar per step would flood the job's log

from aidub_worker import log, model_dir, serve, torch_info

REPO = "fishaudio/drama-3"
TAGS = {"ANGRY": "[angry]", "HAPPY": "[excited]", "SAD": "[sad]", "FEARFUL": "[scared]",
        "SURPRISED": "[surprised]", "DISGUSTED": "[disgusted]"}
PEAK = 0.95
state = {"prompts": {}}


def _src():
    src = Path(sys.prefix) / "src" / "fish-speech"
    if src.exists() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def _weights(repo: str) -> Path:
    from huggingface_hub import snapshot_download
    target = Path(model_dir()) / "fish" / repo.split("/")[-1].lower()
    if not (target / "config.json").exists() or not (target / "codec.pth").exists():
        snapshot_download(repo, local_dir=str(target))
    return target


# Offloaded experts -------------------------------------------------------------------------
# The old copy (fast_offload: false) gathered a step's experts out of pinned RAM with an
# index (w[ids] makes a new, pageable tensor: a CPU copy of ~150 MB a layer), then copied
# that to the GPU, which from pageable memory runs synchronously at a fraction of the bus's
# speed; and a fresh GPU tensor every layer and step. The fast copy keeps one pool of fixed
# GPU slots, each holding one expert of one layer; each expert a step needs and no slot
# holds is copied straight from its pinned slice into a free or least recently used slot
# (DMA, on a side stream the computation then waits for). The pool's size beyond one
# step's needs is expert_cache_gb: experts a later step uses again are already there.
offload = {"fast": True, "cache_gb": 3.0, "stats_every": 20}
MIN_SLOTS = 16       # one step's experts (8 per token while generating) always fit


class ExpertSlots:
    """Which GPU slot holds which (layer, expert), least recently used first. Pure
    bookkeeping (no torch), so it can be tested without a GPU."""

    def __init__(self, slots: int):
        from collections import OrderedDict
        self.slots = int(slots)
        self.where: "OrderedDict[tuple[int, int], int]" = OrderedDict()
        self.free = list(range(self.slots - 1, -1, -1))
        self.hits = self.misses = 0

    def place(self, layer: int, experts: list[int]) -> tuple[list[int], list[tuple[int, int]]] | None:
        """The slot of each expert (in the order given) and the (expert, slot) copies to make
        first; None when the step needs more experts than there are slots."""
        want = list(dict.fromkeys(int(e) for e in experts))
        if len(want) > self.slots:
            return None
        mine = set(want)
        for e in want:  # experts already here are this step's: the last to go
            if (layer, e) in self.where:
                self.where.move_to_end((layer, e))
                self.hits += 1
        copies = []
        for e in want:
            if (layer, e) in self.where:
                continue
            if self.free:
                slot = self.free.pop()
            else:
                victim = next(k for k in self.where if not (k[0] == layer and k[1] in mine))
                slot = self.where.pop(victim)
            self.where[(layer, e)] = slot
            copies.append((e, slot))
            self.misses += 1
        return [self.where[(layer, int(e))] for e in experts], copies


def pool_slots(cache_gb: float, expert_bytes: int, least: int = MIN_SLOTS) -> int:
    """Slots in the pool: what expert_cache_gb holds, never fewer than one step needs."""
    return max(int(least), int(float(cache_gb) * 2 ** 30 // max(1, int(expert_bytes))))


class OffloadStats:
    """Time copying experts against time computing with them, for benchmarking: CUDA events
    around each, read (one synchronise) only when reported."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.copy_events, self.compute_events = [], []
        self.steps = self.fallbacks = self.copied = 0
        self.wait_s = 0.0

    def report(self, slots: "ExpertSlots | None", lines: int) -> str:
        import torch
        torch.cuda.synchronize()
        copy_ms = sum(a.elapsed_time(b) for a, b in self.copy_events)
        compute_ms = sum(a.elapsed_time(b) for a, b in self.compute_events)
        seen = (slots.hits + slots.misses) if slots else 0
        text = (f"experts over the last {lines} lines: {self.steps} layer steps, copying {copy_ms / 1000:.1f} s "
                f"({self.copied / 2 ** 30:.1f} GB), computing {compute_ms / 1000:.1f} s, waiting to know the "
                f"experts {self.wait_s:.1f} s; " + (f"{slots.hits / seen:.0%} already on the GPU ({slots.slots} slots)"
                                                     if seen else "no slots") +
                (f"; {self.fallbacks} steps too big for the slots, copied the old way" if self.fallbacks else ""))
        if slots:
            slots.hits = slots.misses = 0
        self.reset()
        return text


def _offload(layers: int) -> None:
    """Keep the routed experts of the last `layers` layers in RAM, fetching the ones each step uses."""
    import time

    import torch
    from fish_speech.models.text2semantic.fish_omni import backbone as B, moe as M
    from fish_speech.models.text2semantic.fish_omni.fp8_moe import fp8_moe_forward
    if getattr(B.FishOmniBackbone, "_aidub", False):
        return
    B.FishOmniBackbone._aidub = True
    cuda = torch.device("cuda:0")

    def materialize(self, devices):
        n = len(self.model.layers)
        off = set(range(max(0, n - layers), n))
        for m in (self.model.embed_tokens, self.model.norm, self.lm_head):
            m.to_empty(device=cuda)
        for i, layer in enumerate(self.model.layers):
            if i not in off:
                layer.to_empty(device=cuda)
                continue
            ex = layer.mlp._modules.pop("experts")
            layer.to_empty(device=cuda)
            ex.to_empty(device="cpu")
            ex.aidub_offloaded, ex.aidub_layer = True, i
            layer.mlp._modules["experts"] = ex
        self.inverse_frequencies.clear()
        if off:
            log(f"experts of layers {min(off)}-{max(off)} kept in RAM")

    keys = ("w13_weight", "w13_scale_inv", "w2_weight", "w2_scale_inv")
    first = M.MoEExperts.forward
    stats = state.setdefault("offload_stats", OffloadStats())

    def pin(self):
        if not getattr(self, "aidub_pinned", False):
            for k in keys:
                setattr(self, k, getattr(self, k).pin_memory())
            self.aidub_pinned = True

    def old_forward(self, x, topk_ids, topk_weights):
        ids = torch.unique(topk_ids)
        on_cpu = ids.cpu()
        pick = lambda w: M.select_fp8(w, on_cpu) if w.dtype == M.FP8_DTYPE else w[on_cpu]  # noqa: E731
        w13, s13, w2, s2 = (pick(getattr(self, k)).to(x.device, non_blocking=True) for k in keys)
        return fp8_moe_forward(x, torch.searchsorted(ids, topk_ids), topk_weights, w13, s13, w2, s2)

    def the_pool(self, device):
        """The GPU slots, made at the first step (all offloaded layers' experts are one shape)."""
        pool = state.get("expert_pool")
        if pool is None:
            ws = [getattr(self, k) for k in keys]
            per = sum(w[0].numel() * w.element_size() for w in ws)
            n = pool_slots(offload["cache_gb"], per)
            bufs = [torch.empty((n, *w.shape[1:]), dtype=w.dtype, device=device) for w in ws]
            pool = state["expert_pool"] = {"slots": ExpertSlots(n), "bufs": bufs, "bytes": per,
                                           "raw": [b.view(torch.uint8) for b in bufs],
                                           "stream": torch.cuda.Stream(device=device)}
            log(f"expert slots on the GPU: {n} ({n * per / 2 ** 30:.1f} GB, {per / 2 ** 20:.0f} MB an expert)")
        return pool

    def fast_forward(self, x, topk_ids, topk_weights):
        pool = the_pool(self, x.device)
        if getattr(self, "aidub_fits", None) is None:
            self.aidub_fits = all(getattr(self, k).shape[1:] == buf.shape[1:] and getattr(self, k).dtype == buf.dtype
                                  for k, buf in zip(keys, pool["bufs"]))
            if not self.aidub_fits:
                log(f"layer {self.aidub_layer}'s experts are another shape: copied the old way")
        if not self.aidub_fits:
            return old_forward(self, x, topk_ids, topk_weights)
        timing = offload["stats_every"] > 0
        ids = torch.unique(topk_ids)
        t0 = time.perf_counter()
        host = ids.tolist()  # the one wait each step: which experts to copy is decided here
        stats.wait_s += time.perf_counter() - t0
        placed = pool["slots"].place(self.aidub_layer, host)
        if placed is None:  # a long prompt's first step can use more experts than there are slots
            stats.fallbacks += 1
            return old_forward(self, x, topk_ids, topk_weights)
        slots, copies = placed
        compute = torch.cuda.current_stream(x.device)
        if copies:
            side = pool["stream"]
            side.wait_stream(compute)  # a slot reused here is no longer being read by an earlier layer
            with torch.cuda.stream(side):
                if timing:
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(side)
                if getattr(self, "aidub_raw", None) is None:  # (bytes: float8 has few kernels of its own)
                    self.aidub_raw = [getattr(self, k).view(torch.uint8) for k in keys]
                for e, slot in copies:
                    for src, raw in zip(self.aidub_raw, pool["raw"]):
                        raw[slot].copy_(src[e], non_blocking=True)  # pinned slice -> slot: DMA, no staging
                if timing:
                    b.record(side)
                    stats.copy_events.append((a, b))
            compute.wait_stream(side)
            stats.copied += len(copies) * pool["bytes"]
        where = torch.tensor(slots, dtype=topk_ids.dtype).to(x.device, non_blocking=True)
        if timing:
            c, d = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            c.record(compute)
        out = fp8_moe_forward(x, where[torch.searchsorted(ids, topk_ids)], topk_weights, *pool["bufs"])
        if timing:
            d.record(compute)
            stats.compute_events.append((c, d))
        stats.steps += 1
        return out

    def forward(self, x, topk_ids, topk_weights):
        if not getattr(self, "aidub_offloaded", False):
            return first(self, x, topk_ids, topk_weights)
        pin(self)
        if offload["fast"] and x.is_cuda:
            return fast_forward(self, x, topk_ids, topk_weights)
        return old_forward(self, x, topk_ids, topk_weights)

    B.FishOmniBackbone.materialize = materialize
    M.MoEExperts.forward = forward


def _offload_report(lines: int) -> None:
    stats = state.get("offload_stats")
    if stats is not None and (stats.steps or stats.fallbacks):
        log(stats.report((state.get("expert_pool") or {}).get("slots"), lines))


def load(args):
    import torch
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="WARNING")  # fish-speech logs every chunk it generates
    _src()
    from fish_speech.models.text2semantic import inference as I
    from fish_speech.models.text2semantic.fish_omni import model as FM
    d = _weights(args.get("model") or REPO)
    layers = int(args.get("offload_layers", 22))
    card_gb = torch.cuda.mem_get_info()[1] / 2 ** 30
    if card_gb >= 46:  # the whole model fits
        layers = 0
    offload.update(fast=bool(args.get("fast_offload", True)), cache_gb=float(args.get("expert_cache_gb", 3)),
                   stats_every=int(args.get("stats_every", 20)))
    _offload(layers)
    state["m"] = FM.FishOmniModel.from_pretrained(d, devices=["cuda:0"], tower_device="cuda:0", dtype=torch.bfloat16)
    state["codec"] = I.load_codec_model(I.resolve_codec_path(d, None), "cuda:0", state["m"].dtype)
    state["I"], state["prompts"] = I, {}
    return {"model": args.get("model") or REPO, "duration_control": False, "emotion_ref": False,
            "emotion_vector": False, "emotion_tags": True, "sample_rate": int(state["codec"].sample_rate),
            "offload_layers": layers, "fast_offload": offload["fast"] and layers > 0}


def _prompt(ref: str):
    key = (ref, os.path.getmtime(ref))
    if key not in state["prompts"]:
        state["prompts"][key] = state["I"].encode_audio(ref, state["codec"], "cuda:0").cpu()
    return state["prompts"][key]


def synthesize(args):
    """Items: text, speaker_ref (a designed voice), speaker_text (its words), emotion (a line's
    emotion tag, optional), seed, out."""
    import numpy as np
    import soundfile as sf
    import torch
    I, done = state["I"], []
    for it in args["items"]:
        out = Path(it["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            if it.get("seed") is not None:
                torch.manual_seed(int(it["seed"]))
            text = "<|speaker:0|>" + TAGS.get(str(it.get("emotion", "")).upper(), "") + it["text"]
            codes = [r.codes for r in I.generate_long(
                model=state["m"], device="cuda:0", decode_one_token=None, text=text,
                prompt_text=["<|speaker:0|>" + it.get("speaker_text", "")], prompt_tokens=[_prompt(it["speaker_ref"])])
                if r.action == "sample"]
            if not codes:
                raise RuntimeError("no speech generated")
            wav = I.decode_to_audio(torch.cat(codes, dim=1).to("cuda:0"), state["codec"]).cpu().float().numpy()
            peak = float(np.abs(wav).max()) if wav.size else 0.0
            sf.write(str(out), wav * (PEAK / peak) if peak > PEAK else wav, int(state["codec"].sample_rate))
            done.append(str(out))
        except Exception as exc:
            log(f"synthesis failed for {out.name}: {exc}")
        state["lines"] = state.get("lines", 0) + 1
        every = offload["stats_every"]
        if every > 0 and state["lines"] % every == 0:
            _offload_report(every)
    return {"done": done}


def prefetch(args):
    return {"path": str(_weights(args.get("model") or REPO))}


def doctor(args):
    _src()
    import fish_speech  # noqa: F401
    return torch_info()


if __name__ == "__main__":
    serve({"load": load, "synthesize": synthesize, "prefetch": prefetch, "doctor": doctor})
