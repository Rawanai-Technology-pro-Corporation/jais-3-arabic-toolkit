# ONNX export notes

Exported from [rawanai966/jais-3-0.9b-sft-nothink](https://huggingface.co/rawanai966/jais-3-0.9b-sft-nothink), the 64,250-token conversion of inception42/Jais-3-0.9B (Apache-2.0). Nothing here was trained or fine-tuned. These are exports of an existing derivative conversion.

## What shipped

Three variants, all in [rawanai966/jais-3-0.9b-sft-nothink-onnx](https://huggingface.co/rawanai966/jais-3-0.9b-sft-nothink-onnx):

- fp32 - 4,667,936 bytes of graph plus 4,313,069,568 bytes of external data
- int8 - 1,082,854,399 bytes
- int4 - 4,262,800 bytes of graph plus 1,007,284,608 bytes of external data

All three load in onnxruntime and generate Arabic text through the model's chat template.

## What did not

fp16 and bf16 were attempted and do not load. The torch ONNX exporter raised type errors during export, so neither was shipped. They are left out rather than published broken. The verbatim errors are recorded on the Hugging Face model card for the ONNX repository.
