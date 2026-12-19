# SLANet_plus (converted for MynaOCR)

`slanet_plus.onnx` is PaddleOCR's **SLANet_plus** table-structure model, converted from its Paddle inference format to
ONNX. It is used only when `MynaOcrOptions.SlaNet` is on. Upstream: [`PaddlePaddle/SLANet_plus`](https://huggingface.co/PaddlePaddle/SLANet_plus)
on Hugging Face, by PaddlePaddle, licensed under the Apache License 2.0 (`LICENSE` in this folder). The weights are
unchanged; the conversion changes only the graph's encoding, as described below.

| File | SHA-256 |
| --- | --- |
| upstream `inference.json` | `aba91cd956f4a1648b0f89df94c3cf8acaa066b47e2b689d109843b40d8545a2` |
| upstream `inference.pdiparams` | `012986b0e2bfe90410618bfb4b7cf4fcb6c978caefd84c63c2934f8387b09ab8` |
| paddle2onnx output (`raw.onnx`) | `e0bff8da087f9b83629f1e1a6e0f8252fc2de85a7d80415b3510fc521338da3d` |
| **`slanet_plus.onnx`** (this file) | **`8e849331cab7e3dbc18c4cadf56279acb4c5549da7273fe94a4e323aadca7e09`** |

## Conversion

paddle2onnx 2.1.0, paddlepaddle 3.3.1, onnx 1.17.0 (Python 3.12; paddle2onnx has no wheel for 3.13). The output is
deterministic: the commands below reproduce both hashes.

```sh
uv venv -p 3.12 p2o && uv pip install -p p2o/bin/python paddlepaddle==3.3.1 paddle2onnx==2.1.0 onnx==1.17.0 onnxruntime
hf download PaddlePaddle/SLANet_plus --local-dir SLANet_plus
p2o/bin/paddle2onnx --model_dir SLANet_plus --model_filename inference.json --params_filename inference.pdiparams \
    --save_file raw.onnx --opset_version 17
p2o/bin/python dotnet/tools/slanet/fix_onnx.py raw.onnx slanet_plus.onnx
```

`fix_onnx.py` reshapes the decoder loop's condition to the scalar the graph declares, and rewrites `Tile` as `Expand`
and `OneHot` as `Cast(Equal(..., Range))`; all three are exact (onnxruntime's outputs are bit-identical before and after
the last two). The decoder stays an ONNX `Loop`, which MynaOcr's interpreter runs.

## Shipping

`MynaOcr.Models.csproj` embeds this file as `MynaOcr.Models/slanet_plus.onnx`, so it is extracted with the rest of the
model folder, and packs this README and `LICENSE` under `models/slanet/`. With `MynaOcrOptions.SlaNet` on, the library
reads `MynaOcrOptions.SlaNetModel` when it is set; otherwise `slanet_plus.onnx` in the model folder, else the copy in the
`MynaOCR.Models` package (read from the assembly, also when an explicit `ModelDir` lacks the file).
