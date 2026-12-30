from pathlib import Path
import torch

def ensure_rebuilt_ckpt(out_ckpt: str, cutie_mega: str, proj_patch: str) -> None:
    out_p = Path(out_ckpt)
    patch = torch.load(proj_patch, map_location="cpu", weights_only=True)
    if out_p.exists():
        chk = torch.load(out_p, map_location="cpu", weights_only=True)
        # Validate every projection tensor and, if cutie_mega is present, all non-layer3 base tensors
        for k, v in patch.items():
            if k not in chk or not torch.equal(chk[k], v):
                raise RuntimeError(f"Existing checkpoint {out_p} failed projection tensor verification on key {k}")
        if Path(cutie_mega).is_file():
            base = torch.load(cutie_mega, map_location="cpu", weights_only=True)
            expected_keys = {k for k in base if not k.startswith("pixel_encoder.layer3.")} | set(patch)
            if set(chk.keys()) != expected_keys:
                raise RuntimeError(
                    f"Existing checkpoint {out_p} key mismatch: {len(chk)} vs expected {len(expected_keys)}"
                )
            for k in expected_keys:
                if k in patch:
                    continue
                if not torch.equal(chk[k], base[k]):
                    raise RuntimeError(f"Existing checkpoint {out_p} diverged from {cutie_mega} on key {k}")
            print(f"[ckpt] Reused {out_p}: verified full base ({len(expected_keys)} keys) + {len(patch)} proj tensors", flush=True)
        else:
            print(f"[ckpt] Reused {out_p}: projection-only verification ({len(patch)} keys; base checkpoint not supplied)", flush=True)
        return
    print(f"[ckpt] Rebuilding {out_p} from {cutie_mega} + {proj_patch} ...", flush=True)
    sd = torch.load(cutie_mega, map_location="cpu", weights_only=True)
    for k, v in patch.items():
        sd[k] = v
    # Drop unused ResNet layer3 weights if present (AvitPixelEncoder replaces layer3)
    sd = {k: v for k, v in sd.items() if not k.startswith("pixel_encoder.layer3.")}
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, out_p)
    # Verify exact match of all 4 proj tensors
    chk = torch.load(out_p, map_location="cpu", weights_only=True)
    for k, v in patch.items():
        assert k in chk and torch.equal(chk[k], v), f"Mismatch in rebuilt key {k}"
    print(f"[ckpt] Verified {len(patch)} proj keys, {len(chk)} total tensors -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB)", flush=True)


