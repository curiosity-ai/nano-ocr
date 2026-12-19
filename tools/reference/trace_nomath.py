"""The Python pipeline with the formula models absent: the reference for NanoOcrOptions.Math = false.

Builds a copy of the model folder (symbolic links) without formdet.onnx, mathenc.onnx, mathdec.onnx and
glyphtree_mt.onnx, which is how the Python Converter runs without formula reading (Converter.__init__ loads MathV1 only
when all of formdet / mathenc / mathdec / mathv1.json exist, and GlyphTree only when glyphtree(_mt).onnx exists), and
records the corpus with trace_models.py into tests/fixtures/trace_nomath/<doc>/ (model runs, pages.json).

  python tools/reference/trace_nomath.py [docs...] [--models DIR]
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))
MATH = {"formdet.onnx", "mathenc.onnx", "mathdec.onnx", "glyphtree_mt.onnx", "glyphtree.onnx"}


def main():
    args = sys.argv[1:]
    models = os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models")
    if "--models" in args:
        i = args.index("--models")
        models = args[i + 1]
        del args[i:i + 2]
    models = os.path.abspath(models)
    with tempfile.TemporaryDirectory() as tmp:
        for f in os.listdir(models):
            if f not in MATH:
                os.symlink(os.path.join(models, f), os.path.join(tmp, f))
        out = os.path.join(DOTNET, "tests", "fixtures", "trace_nomath")
        subprocess.run([sys.executable, os.path.join(HERE, "trace_models.py"), *args, "--models", tmp, "--out", out], check=True)


if __name__ == "__main__":
    main()
