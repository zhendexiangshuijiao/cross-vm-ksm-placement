#!/usr/bin/env python3
"""
Extract 4 KiB target and canary pages directly from a local safetensors model
checkpoint and write XOR-0xA5 masked template files (`target_*.xor`, `canary_*.xor`).

Why XOR-masking?
  Storing raw 4 KiB templates on disk inside peer-vm would leave duplicate copies
  in the guest OS page cache. Masking on disk and decoding only into peer-vm's
  explicit anonymous pool guarantees zero accidental page-cache KSM merges.

Pure Python stdlib — does not require PyTorch on the host.
"""
import argparse
import hashlib
import json
import os
import struct

PAGE_SIZE = 4096
XOR_MASK = 0xA5
DEFAULT_TENSOR_KEY = "down_blocks.2.attentions.1.transformer_blocks.0.attn2.to_k.weight"
DEFAULT_FLAT_IDX = 1068489


def resolve_safetensors_path(model_path: str) -> str:
    if os.path.isfile(model_path):
        return model_path
    candidate = os.path.join(model_path, "unet", "diffusion_pytorch_model.safetensors")
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError(
        "Could not locate safetensors file at %s or %s" % (model_path, candidate)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract XOR-masked 4 KiB template pages from safetensors.")
    ap.add_argument(
        "--model-path",
        required=True,
        help="Path to Diffusers model directory or direct path to a .safetensors file.",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for target_*.xor / canary_*.xor.")
    ap.add_argument("--tensor-key", default=DEFAULT_TENSOR_KEY)
    ap.add_argument("--flat-idx", type=int, default=DEFAULT_FLAT_IDX)
    ap.add_argument("--num-trials", type=int, default=10, help="Total target/canary pairs (T0 + N-1 extra).")
    args = ap.parse_args()

    sf_path = resolve_safetensors_path(args.model_path)
    os.makedirs(args.out_dir, exist_ok=True)

    with open(sf_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        if args.tensor_key not in header:
            raise KeyError("Tensor key '%s' not found in %s" % (args.tensor_key, sf_path))

        meta = header[args.tensor_key]
        dtype = meta["dtype"]
        if dtype != "F32":
            raise ValueError("Expected F32 tensor, got dtype=%s" % dtype)
        start_off, end_off = meta["data_offsets"]
        num_elems = (end_off - start_off) // 4
        if not (0 <= args.flat_idx < num_elems):
            raise IndexError("flat_idx=%d out of range [0, %d)" % (args.flat_idx, num_elems))

        data_base = 8 + header_len + start_off
        elem_file_off = data_base + args.flat_idx * 4
        target_page_off = elem_file_off & ~(PAGE_SIZE - 1)

        f.seek(elem_file_off)
        raw_bytes = f.read(4)
        raw_u32 = struct.unpack("<I", raw_bytes)[0]
        raw_f32 = struct.unpack("<f", raw_bytes)[0]

        offsets_in_pages = [0] + [2 + i * 4 for i in range(max(0, args.num_trials - 1))]
        manifest_pages = []

        for idx, poff in enumerate(offsets_in_pages):
            p_off = target_page_off + poff * PAGE_SIZE
            c_off = p_off + PAGE_SIZE
            f.seek(p_off)
            p_bytes = f.read(PAGE_SIZE)
            f.seek(c_off)
            c_bytes = f.read(PAGE_SIZE)
            if len(p_bytes) != PAGE_SIZE or len(c_bytes) != PAGE_SIZE:
                raise EOFError("Unexpected EOF reading page %d at offset %d" % (idx, p_off))

            t_out = os.path.join(args.out_dir, "target_%d.xor" % idx)
            c_out = os.path.join(args.out_dir, "canary_%d.xor" % idx)
            with open(t_out, "wb") as tf:
                tf.write(bytes(b ^ XOR_MASK for b in p_bytes))
            with open(c_out, "wb") as cf:
                cf.write(bytes(b ^ XOR_MASK for b in c_bytes))

            manifest_pages.append(
                {
                    "trial": idx,
                    "page_offset_from_target": poff,
                    "target_file_offset": p_off,
                    "target_sha256": hashlib.sha256(p_bytes).hexdigest(),
                    "canary_file_offset": c_off,
                    "canary_sha256": hashlib.sha256(c_bytes).hexdigest(),
                }
            )

    manifest = {
        "safetensors_file": os.path.basename(sf_path),
        "tensor_key": args.tensor_key,
        "flat_idx": args.flat_idx,
        "in_page_byte_offset": elem_file_off - target_page_off,
        "weight_raw_hex": hex(raw_u32),
        "weight_val": raw_f32,
        "xor_mask_hex": hex(XOR_MASK),
        "num_trials": len(manifest_pages),
        "pages": manifest_pages,
    }
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w") as mf:
        json.dump(manifest, mf, indent=2)

    print(
        "[EXTRACT] Wrote %d target/canary XOR template pairs to %s (T0 raw=%s, sha256=%s...)"
        % (len(manifest_pages), args.out_dir, hex(raw_u32), manifest_pages[0]["target_sha256"][:16])
    )


if __name__ == "__main__":
    main()
