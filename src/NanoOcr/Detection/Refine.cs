using NanoOcr.Imaging;
using NanoOcr.Onnx;

namespace NanoOcr;

/// <summary>
/// Port of <c>refine.py</c>: the line-refine net (<c>refine.onnx</c>) maps a detector line's (centre, H) to the font
/// box's (centre, H), from a second, higher-resolution look at the line.
/// </summary>
public sealed class Refiner
{
    /// <summary><c>RH</c>, <c>RW</c>, <c>CUT</c>: must match train/refine_data.py.</summary>
    public const int RH = 48, RW = 320;

    /// <inheritdoc cref="RH"/>
    public const double CutFactor = 1.6;

    /// <summary><c>BATCH</c>.</summary>
    public const int Batch = 64;

    private readonly IModelSession _sess;

    /// <summary><c>Refiner(onnx_path, threads)</c>.</summary>
    public Refiner(string onnxPath, ModelProvider provider)
    {
        _sess = provider.Open(onnxPath);
    }

    /// <summary>A refiner over an existing session.</summary>
    public Refiner(IModelSession session)
    {
        _sess = session;
    }

    /// <summary>
    /// <c>refine_crop(gray, centre, H)</c>: the line's ink strip cut at <c>H·CUT</c>, resized to 48 rows (width in
    /// proportion, centre 320 columns kept), as uint8 <c>round(clip(ink, 0, 1)·255)</c>.
    /// </summary>
    public static GrayImage RefineCrop(GrayImage gray, ReadOnlySpan<float> centre, double h, CropState state)
    {
        FloatImage strip = Crop.StripInk(gray, centre, h * CutFactor, state).Ink;
        int sh = strip.Height, sw = strip.Width;
        int ow = (int)Math.Max(8, NpDet.Round(sw * RH / (double)Math.Max(sh, 1)));
        FloatImage im = Cv.Resize(strip, ow, RH, sh > RH ? Interpolation.Area : Interpolation.Linear);
        if (ow > RW)
        {
            int s = (ow - RW) / 2;
            im = im.Columns(s, RW);
        }

        var o = new GrayImage(im.Width, im.Height);
        for (int i = 0; i < im.Width * im.Height; i++)
        {
            float v = im.Data[i];
            v = v < 0f ? 0f : v > 1f ? 1f : v;
            o.Pixels[i] = (byte)MathF.Round(v * 255f, MidpointRounding.ToEven);
        }

        return o;
    }

    /// <summary>
    /// <c>__call__(gray, lines_cen_H)</c>: per line, (centre moved by <c>clip(ty, ±0.5)·H</c>, <c>H·exp(clip(th, ±0.7))</c>).
    /// Batches of <see cref="Batch"/> lines, each zero-padded to its widest crop (<c>MYNA_LINE_ISOLATE</c> defaults off).
    /// </summary>
    public List<(float[] Centre, double H)> Run(GrayImage gray, IReadOnlyList<(float[] Centre, double H)> lines, CropState state)
    {
        var res = new (float[], double)[lines.Count];
        GrayImage[] all = Crop.Map(lines.Count, state, (j, st) => RefineCrop(gray, lines[j].Centre, lines[j].H, st));
        int nBatches = (lines.Count + Batch - 1) / Batch;
        Core.Parallelism.Jobs([.. Enumerable.Range(0, nBatches).Select(b => (double)Math.Min(Batch, lines.Count - (b * Batch)))], bi =>
        {
            int i = bi * Batch;
            int nb = Math.Min(Batch, lines.Count - i);
            GrayImage[] xs = all[i..(i + nb)];
            int w = xs.Max(x => x.Width);
            var data = new float[nb * RH * w];
            var widths = new long[nb];
            for (int j = 0; j < nb; j++)
            {
                GrayImage x = xs[j];
                widths[j] = x.Width;
                for (int y = 0; y < RH; y++)
                {
                    for (int c = 0; c < x.Width; c++)
                    {
                        data[(((j * RH) + y) * w) + c] = (float)(x.Pixels[(y * x.Width) + c] / 255.0);
                    }
                }
            }

            Tensor[] outs = _sess.Run(null, new Dictionary<string, Tensor>
            {
                ["x"] = Tensor.FromFloats(data, nb, 1, RH, w),
                ["w"] = Tensor.FromLongs(widths, nb),
            });
            ReadOnlySpan<float> o = outs[0].Floats;
            for (int j = 0; j < nb; j++)
            {
                float th = o[j * 2], ty = o[(j * 2) + 1];
                var (c, h) = lines[i + j];
                float[] c2 = (float[])c.Clone();
                float dy = (float)((double)Detect.Clip(ty, -0.5f, 0.5f) * h);
                for (int k = 1; k < c2.Length; k += 2) c2[k] += dy;
                res[i + j] = (c2, h * NpDet.ExpF(Detect.Clip(th, -0.7f, 0.7f)));
            }

            foreach (Tensor t in outs) t.Release();
        });

        return [.. res];
    }

    /// <inheritdoc cref="Run(GrayImage, IReadOnlyList{ValueTuple{float[], double}}, CropState)"/>
    public List<(float[] Centre, double H)> Run(GrayImage gray, IReadOnlyList<(float[] Centre, double H)> lines) => Run(gray, lines, Crop.Default);
}
