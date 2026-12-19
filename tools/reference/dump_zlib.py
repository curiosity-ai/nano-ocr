"""zlib.compress fixtures for the C# deflate port (Output/Zlib.cs): tests/fixtures/output/zlib.json, a list of
{level, input (base64), output (base64)}: random bytes, text, long runs, PDF content-stream-like operators, inputs past
the 64 KiB window (slides) and past 16383 symbols (several blocks), empty and tiny inputs.

  /home/user/pyref/bin/python tools/reference/dump_zlib.py [--out DIR]
"""
import argparse
import base64
import json
import os
import random
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "output"))
    a = ap.parse_args()
    rng = random.Random(7)
    words = open(os.path.join(os.environ.get("MYNA_OCR_SRC") or os.path.join(DOTNET, "..", "myna-ocr"), "README.md"), encoding="utf-8").read().split() if os.path.exists(
        os.path.join(os.environ.get("MYNA_OCR_SRC") or os.path.join(DOTNET, "..", "myna-ocr"), "README.md")) else ["lorem", "ipsum", "dolor"]
    inputs = [b"", b"a", b"ab", b"abc", b"aaaa", b"abcabcabcabc", bytes(1000), bytes(300000)]
    for n in (10, 100, 1000, 5000, 40000, 70000, 140000, 400000):
        inputs.append(bytes(rng.randrange(256) for _ in range(n)))
        inputs.append(" ".join(rng.choice(words) for _ in range(n // 6)).encode()[:n])
        inputs.append(bytes(rng.choice(b"ab") for _ in range(n)))
        inputs.append("\n".join(f"/F0 {rng.uniform(1, 40):.2f} Tf {rng.uniform(10, 300):.2f} Tz 1 0 -0 1 {rng.uniform(0, 600):.2f} "
                                f"{rng.uniform(0, 800):.2f} Tm <{''.join(f'{rng.randrange(1, 300):04X}' for _ in range(rng.randint(1, 12)))}> Tj"
                                for _ in range(n // 60 + 1)).encode())
    out = []
    for data in inputs:
        for level in (6, 9, 4):
            if level != 6 and len(data) > 50000:
                continue
            out.append({"level": level, "input": base64.b64encode(data).decode(),
                        "output": base64.b64encode(zlib.compress(data, level)).decode()})
    with open(os.path.join(a.out, "zlib.json"), "w") as f:
        json.dump(out, f)
    print(len(out), "cases")


if __name__ == "__main__":
    main()
