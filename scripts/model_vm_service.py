#!/usr/bin/env python3
"""
Guest-side model service running inside `model-vm`.

Loads an unmodified FP32 Diffusers Stable Diffusion model from a private virtual
block device, resolves live guest-physical addresses (GPAs) of the tracked weight
pages and adjacent canary pages, serves triggered CPU inference requests, and
refreshes live GPAs after every inference pass.
"""
import argparse
import ctypes
import hashlib
import json
import os
import struct
import time

from PIL import Image
import torch
from diffusers import StableDiffusionImg2ImgPipeline

PAGE_SIZE = 4096
DEFAULT_TARGET_KEY = "down_blocks.2.attentions.1.transformer_blocks.0.attn2.to_k.weight"
DEFAULT_FLAT_IDX = 1068489


def gva_to_gpa(gva: int) -> int:
    with open("/proc/self/pagemap", "rb") as f:
        f.seek((gva // PAGE_SIZE) * 8)
        entry = struct.unpack("Q", f.read(8))[0]
    if not ((entry >> 63) & 1):
        raise RuntimeError("GVA %s not present in guest RAM!" % hex(gva))
    pfn = entry & ((1 << 55) - 1)
    return (pfn * PAGE_SIZE) + (gva % PAGE_SIZE)


def find_vma(addr: int) -> str:
    with open("/proc/self/maps", "r") as f:
        for line in f:
            lo, hi = (int(x, 16) for x in line.split()[0].split("-"))
            if lo <= addr < hi:
                return line.strip()
    return "UNKNOWN"


def save_state(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def collect_pages(target_page_gva: int, offsets_in_pages):
    pages_info = []
    for idx, poff in enumerate(offsets_in_pages):
        p_gva = target_page_gva + poff * PAGE_SIZE
        c_gva = p_gva + PAGE_SIZE
        p_bytes = ctypes.string_at(p_gva, PAGE_SIZE)
        c_bytes = ctypes.string_at(c_gva, PAGE_SIZE)
        pages_info.append(
            {
                "trial": idx,
                "page_offset_from_target": poff,
                "target_gva": hex(p_gva),
                "target_gpa": hex(gva_to_gpa(p_gva)),
                "target_sha256": hashlib.sha256(p_bytes).hexdigest(),
                "canary_gva": hex(c_gva),
                "canary_gpa": hex(gva_to_gpa(c_gva)),
                "canary_sha256": hashlib.sha256(c_bytes).hexdigest(),
            }
        )
    return pages_info


def main() -> None:
    ap = argparse.ArgumentParser(description="Guest-side SD-v2 model service for cross-VM KSM verification.")
    ap.add_argument("--model-dir", default="/mnt/model")
    ap.add_argument("--tensor-key", default=DEFAULT_TARGET_KEY)
    ap.add_argument("--flat-idx", type=int, default=DEFAULT_FLAT_IDX)
    ap.add_argument("--expected-raw", default="", help="Optional hex uint32 assertion (e.g. 0xbe9bc67c).")
    ap.add_argument("--state-file", default="/tmp/model_state.json")
    ap.add_argument("--trigger-infer", default="/tmp/do_infer")
    ap.add_argument("--num-extra-pages", type=int, default=9)
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--infer-steps", type=int, default=4)
    ap.add_argument("--no-attention-slicing", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        args.model_dir, torch_dtype=torch.float32, local_files_only=True
    )
    pipe.to("cpu")
    if not args.no_attention_slicing:
        pipe.enable_attention_slicing()
    load_sec = time.time() - t0

    tensor = pipe.unet.state_dict()[args.tensor_key]
    val = tensor.view(-1)[args.flat_idx].item()
    raw = struct.unpack("<I", struct.pack("<f", val))[0]
    if args.expected_raw:
        expected = int(args.expected_raw, 16)
        if raw != expected:
            raise AssertionError("Unexpected weight raw %s != %s" % (hex(raw), hex(expected)))

    elem_gva = tensor.data_ptr() + args.flat_idx * 4
    target_page_gva = elem_gva & ~(PAGE_SIZE - 1)
    offsets_in_pages = [0] + [2 + i * 4 for i in range(args.num_extra_pages)]
    pages_info = collect_pages(target_page_gva, offsets_in_pages)

    state = {
        "pid": os.getpid(),
        "load_sec": round(load_sec, 3),
        "tensor_key": args.tensor_key,
        "flat_idx": args.flat_idx,
        "weight_raw_hex": hex(raw),
        "weight_val": val,
        "tensor_data_ptr": hex(tensor.data_ptr()),
        "in_page_byte_offset": elem_gva - target_page_gva,
        "vma": find_vma(target_page_gva),
        "pages": pages_info,
        "inference_count": 0,
        "inference_secs": [],
        "post_infer_target_gpa": None,
        "post_infer_raw_hex": None,
    }
    save_state(args.state_file, state)
    print(
        "[MODEL-VM] Loaded model in %.2fs. Target GPA=%s raw=%s"
        % (load_sec, pages_info[0]["target_gpa"], hex(raw)),
        flush=True,
    )

    while True:
        if os.path.exists(args.trigger_infer):
            os.remove(args.trigger_infer)
            t_inf = time.time()
            init_img = Image.new("RGB", (args.img_size, args.img_size), color=(128, 128, 128))
            gen = torch.Generator(device="cpu").manual_seed(42)
            with torch.no_grad():
                out = pipe(
                    prompt="a passenger airplane flying through the air",
                    image=init_img,
                    strength=0.5,
                    num_inference_steps=args.infer_steps,
                    guidance_scale=7.5,
                    generator=gen,
                ).images[0]
            inf_sec = round(time.time() - t_inf, 3)
            next_cnt = state["inference_count"] + 1
            out.save("/tmp/model_infer_%d.png" % next_cnt)
            post_val = tensor.view(-1)[args.flat_idx].item()
            post_raw = struct.unpack("<I", struct.pack("<f", post_val))[0]
            state["pages"] = collect_pages(target_page_gva, offsets_in_pages)
            state["inference_count"] = next_cnt
            state["inference_secs"].append(inf_sec)
            post_gpa = state["pages"][0]["target_gpa"]
            state["post_infer_target_gpa"] = post_gpa
            state["post_infer_raw_hex"] = hex(post_raw)
            save_state(args.state_file, state)
            print(
                "[MODEL-VM] Inference #%d done in %ss. GPA=%s raw=%s"
                % (next_cnt, inf_sec, post_gpa, hex(post_raw)),
                flush=True,
            )
        time.sleep(0.3)


if __name__ == "__main__":
    main()
