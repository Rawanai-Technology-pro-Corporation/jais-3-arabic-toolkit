# Jais-3 Arabic Toolkit

Conversion and export utilities for [inception42/Jais-3-0.9B](https://huggingface.co/inception42/Jais-3-0.9B), released under Apache-2.0.

**This repository is a derivative conversion, not original pretraining.** No model was trained here. Everything below operates on weights published by inception42. The only change is to the vocabulary and the embedding rows that go with it. The base model, its tokenizer and its licence belong to the Jais authors.

## What this does

`convert_to_64250.py` takes the base model at one revision and produces a 64,250-token variant with the six reasoning control tokens removed:

- `<ifm|think>` - id 64029
- `</ifm|think>` - id 64030
- `<ifm|think_fast>` - id 64050
- `</ifm|think_fast>` - id 64051
- `<ifm|think_faster>` - id 64052
- `</ifm|think_faster>` - id 64053

The tokenizer entries are dropped, every id above the removed ones shifts down by the number of removed ids below it, and the matching rows are deleted from `model.embed_tokens.weight` and `lm_head.weight`, which are rebuilt at 64,250 x 1,536. The pad token moves from 64,255 to 64,249. Every other tensor is copied through byte for byte, so the output differs from the source only in the vocabulary.

The script needs no PyTorch. It reads and writes safetensors headers itself and streams tensor bytes, so it runs in under 2 GB of RAM.

```
python convert_to_64250.py SRC_DIR OUT_DIR
```

`SRC_DIR` holds the shards, `tokenizer.json`, `tokenizer_config.json`, `config.json`, `generation_config.json` and `chat_template.jinja` of the base model at one revision. The output is a new set of shards plus a rewritten tokenizer and configs, and a plain chat template with no `reasoning_effort` argument.

Conversion was run on branch `SFT`, commit `ad64eea2a1846060fd85bb91bef7c49cd7873417`.

## Published artefacts

Weights are hosted on Hugging Face, not in this repository:

- [rawanai966/jais-3-0.9b-sft-nothink](https://huggingface.co/rawanai966/jais-3-0.9b-sft-nothink) - the converted model
- [rawanai966/jais-3-0.9b-sft-nothink-gguf](https://huggingface.co/rawanai966/jais-3-0.9b-sft-nothink-gguf) - Q4_0, Q4_K_M, Q5_0, Q5_K_M, Q6_K, Q8_0, bf16, f16
- [rawanai966/jais-3-0.9b-sft-nothink-onnx](https://huggingface.co/rawanai966/jais-3-0.9b-sft-nothink-onnx) - fp32, int8, int4

## Notes

`ONNX_EXPORT_NOTES.md` records how the ONNX exports went, including the two precisions that do not load.

## Licence

Apache-2.0, inherited from the base model. See `LICENSE`. If you redistribute anything built with these scripts, keep the attribution to inception42/Jais-3-0.9B and state that it is a derivative.
