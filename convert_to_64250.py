#!/usr/bin/env python3
"""Convert inception42/Jais-3-0.9B (branch SFT) from a 64,256 to a 64,250 vocabulary.

Removes the six reasoning control tokens and nothing else:

    <ifm|think>          64029      <ifm|think_fast>     64050
    </ifm|think>         64030      </ifm|think_fast>    64051
    <ifm|think_faster>   64052      </ifm|think_faster>  64053

The tokenizer entry is dropped, every id above the removed ones shifts down by the
number of removed ids below it, and the matching rows are deleted from
`model.embed_tokens.weight` and `lm_head.weight`. Every other tensor is copied through
byte for byte, so the output differs from the source only in the vocabulary.

No PyTorch needed: it reads and writes safetensors headers itself and streams tensor
bytes, so it runs in well under 2 GB of RAM.

Usage:
    python convert_to_64250.py SRC_DIR OUT_DIR

SRC_DIR holds the shards, tokenizer.json, tokenizer_config.json, config.json,
generation_config.json and chat_template.jinja of the base model at one revision.
The output is a new set of shards plus a rewritten tokenizer, configs and a plain
chat template with no `reasoning_effort` argument.
"""
import json
import os
import struct
import sys

DROP = [64029, 64030, 64050, 64051, 64052, 64053]
OLD_VOCAB = 64256
NEW_VOCAB = OLD_VOCAB - len(DROP)
VOCAB_TENSORS = {"model.embed_tokens.weight", "lm_head.weight"}
MAX_SHARD = 900 * 1024 * 1024

PLAIN_TEMPLATE = """{{- bos_token }}
{%- for message in messages %}
    {{- '<|ifm|im_start|>' + message['role'] + '\\n' + (message['content'] if message['content'] is string else '') + '<|ifm|im_end|>' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|ifm|im_start|>assistant' }}
{%- endif %}
"""


def remap(i):
    return i - sum(1 for d in DROP if d < i)


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def kept_ranges(n_rows):
    keep = [i for i in range(n_rows) if i not in set(DROP)]
    out, start, prev = [], keep[0], keep[0]
    for i in keep[1:]:
        if i == prev + 1:
            prev = i
            continue
        out.append((start, prev + 1))
        start = prev = i
    out.append((start, prev + 1))
    return out


def convert_weights(src_dir, out_dir):
    shard_files = sorted(f for f in os.listdir(src_dir) if f.endswith(".safetensors"))
    if not shard_files:
        raise SystemExit(f"no .safetensors in {src_dir}")
    entries, metadata = [], None
    for fname in shard_files:
        path = os.path.join(src_dir, fname)
        header, data_start = read_header(path)
        metadata = header.pop("__metadata__", metadata)
        for name, info in header.items():
            entries.append((name, info["dtype"], info["shape"], path, data_start,
                            info["data_offsets"]))

    sized = []
    for name, dtype, shape, path, data_start, (s, e) in entries:
        if name in VOCAB_TENSORS:
            if shape[0] != OLD_VOCAB:
                raise SystemExit(f"{name}: unexpected first dim {shape[0]}")
            row_bytes = (e - s) // shape[0]
            sized.append((name, dtype, [NEW_VOCAB] + list(shape[1:]), path,
                          data_start + s, data_start + e, "vocab", row_bytes,
                          shape[0], row_bytes * NEW_VOCAB))
        else:
            sized.append((name, dtype, list(shape), path, data_start + s,
                          data_start + e, "copy", None, None, e - s))

    shards, cur, cur_size = [], [], 0
    for item in sized:
        if cur and cur_size + item[9] > MAX_SHARD:
            shards.append(cur)
            cur, cur_size = [], 0
        cur.append(item)
        cur_size += item[9]
    shards.append(cur)

    os.makedirs(out_dir, exist_ok=True)
    weight_map, total = {}, sum(s[9] for s in sized)
    for idx, shard in enumerate(shards, 1):
        fname = f"model-{idx:05d}-of-{len(shards):05d}.safetensors"
        header, offset = {}, 0
        for item in shard:
            header[item[0]] = {"dtype": item[1], "shape": item[2],
                               "data_offsets": [offset, offset + item[9]]}
            offset += item[9]
            weight_map[item[0]] = fname
        if metadata:
            header["__metadata__"] = metadata
        hbytes = json.dumps(header, separators=(",", ":")).encode()
        hbytes += b" " * ((8 - len(hbytes) % 8) % 8)
        with open(os.path.join(out_dir, fname), "wb") as out:
            out.write(struct.pack("<Q", len(hbytes)))
            out.write(hbytes)
            handles = {}
            for item in shard:
                name, dtype, shape, path, abs_start, abs_end, mode, row_bytes, n_rows, _ = item
                f = handles.setdefault(path, open(path, "rb"))
                ranges = ([(abs_start, abs_end, None)] if mode == "copy" else
                          [(abs_start + rs * row_bytes, abs_start + re_ * row_bytes, None)
                           for rs, re_ in kept_ranges(n_rows)])
                for start, end, _ in ranges:
                    f.seek(start)
                    remaining = end - start
                    while remaining:
                        chunk = f.read(min(64 << 20, remaining))
                        if not chunk:
                            raise SystemExit(f"short read in {name}")
                        out.write(chunk)
                        remaining -= len(chunk)
            for f in handles.values():
                f.close()
        print("wrote", fname, os.path.getsize(os.path.join(out_dir, fname)), flush=True)

    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
    print("tensors:", len(weight_map), "payload bytes:", total)


def convert_metadata(src_dir, out_dir):
    with open(os.path.join(src_dir, "tokenizer.json")) as f:
        tok = json.load(f)
    kept = [t for t in tok["added_tokens"] if t["id"] not in DROP]
    if len(tok["added_tokens"]) - len(kept) != len(DROP):
        raise SystemExit("tokenizer does not carry the six expected thinking tokens")
    for t in kept:
        t["id"] = remap(t["id"])
    tok["added_tokens"] = kept
    tok["model"]["vocab"] = {k: remap(v) for k, v in tok["model"]["vocab"].items()}
    with open(os.path.join(out_dir, "tokenizer.json"), "w") as f:
        json.dump(tok, f, ensure_ascii=False)

    with open(os.path.join(src_dir, "tokenizer_config.json")) as f:
        tcfg = json.load(f)
    dec = tcfg.get("added_tokens_decoder")
    if dec:
        tcfg["added_tokens_decoder"] = {
            str(remap(int(k))): v for k, v in dec.items() if int(k) not in DROP
        }
    tcfg["chat_template"] = PLAIN_TEMPLATE
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
        json.dump(tcfg, f, ensure_ascii=False, indent=2)

    with open(os.path.join(src_dir, "config.json")) as f:
        cfg = json.load(f)
    cfg["vocab_size"] = NEW_VOCAB
    for key in ("pad_token_id", "eos_token_id", "bos_token_id"):
        if isinstance(cfg.get(key), int):
            cfg[key] = remap(cfg[key])
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    with open(os.path.join(src_dir, "generation_config.json")) as f:
        gen = json.load(f)
    eos = gen.get("eos_token_id")
    if isinstance(eos, list):
        gen["eos_token_id"] = [remap(x) for x in eos]
    elif isinstance(eos, int):
        gen["eos_token_id"] = remap(eos)
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump(gen, f, indent=2)
        f.write("\n")

    with open(os.path.join(out_dir, "chat_template.jinja"), "w") as f:
        f.write(PLAIN_TEMPLATE)

    for fname in ("modeling_k2_horizon.py", "configuration_k2_horizon.py", ".gitattributes"):
        src = os.path.join(src_dir, fname)
        if os.path.exists(src):
            with open(src, "rb") as a, open(os.path.join(out_dir, fname), "wb") as b:
                b.write(a.read())
    print("metadata rewritten")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    convert_weights(sys.argv[1], sys.argv[2])
    convert_metadata(sys.argv[1], sys.argv[2])
