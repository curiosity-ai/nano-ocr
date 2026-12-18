using System.Security.Cryptography;
using System.Text.Json;
using MynaOcr.Imaging;
using MynaOcr.Onnx;

namespace MynaOcr.Tests;

/// <summary>
/// Detection/ against the Python pipeline on every corpus document (tools/reference/dump_detection.py): every call the
/// pipeline made to the detector, the column splits, the refine net, the line crops, the ink map, the rules finder, the
/// deskew and the math-box pieces is re-run here on the same input and must give the same output — exactly (floats
/// bit for bit). The models are not run: their recorded onnxruntime outputs are replayed (tests/fixtures/trace) and the
/// inputs this code builds for them are compared with Python's, bit for bit.
/// </summary>
public class DetectionTests
{
    /// <summary>The corpus documents (fixtures/detection) and the synthetic pages (fixtures/detection_synth).</summary>
    public static TheoryData<string, string> Documents()
    {
        var data = new TheoryData<string, string>();
        foreach (string set in new[] { "detection", "detection_synth" })
        {
            string? dir = TestData.Fixtures is { } f ? Path.Combine(f, set) : null;
            if (dir is not null && Directory.Exists(dir))
            {
                foreach (string d in Directory.GetDirectories(dir).Select(Path.GetFileName).Order()!) data.Add(set, d);
            }
        }

        if (data.Count == 0) data.Add("detection", "page_two_column");
        return data;
    }

    /// <summary>One document's recorded calls.</summary>
    private sealed class Doc
    {
        private readonly Dictionary<string, GrayImage> _grays = [];

        public Doc(string set, string name)
        {
            Name = name;
            Set = set;
            Dir = TestData.RequireFixture(Path.Combine(set, name));
            using var j = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "index.json")));
            Calls = [.. j.RootElement.EnumerateArray().Select(e => e.Clone())];
        }

        public string Name { get; }
        public string Set { get; }
        public string Dir { get; }

        /// <summary>The recorded runs of a model, from run <paramref name="first"/> on: the corpus trace, or the synthetic case's own.</summary>
        public TraceSession Session(string model, int first) => Set == "detection"
            ? new TraceSession(TestData.RequireFixture(Path.Combine("trace", Name)), "index.json", model, first)
            : new TraceSession(Dir, "runs.json", model, first);
        public List<JsonElement> Calls { get; }

        public IEnumerable<(JsonElement Meta, Dictionary<string, NpyArray> A)> Of(string func) =>
            Calls.Where(c => c.GetProperty("func").GetString() == func)
                .Select(c => (c, NpzRaw.Load(Path.Combine(Dir, c.GetProperty("file").GetString()!))));

        public GrayImage Gray(string key)
        {
            if (!_grays.TryGetValue(key, out GrayImage? g))
            {
                NpyArray a = NpzRaw.Load(Path.Combine(Dir, key + ".npz"))["g"];
                _grays[key] = g = new GrayImage(a.Cols, a.Rows, a.Bytes);
            }

            // A fresh object per use: the C# caches (pyramid, rules, page_bg) key on identity, as the Python's do.
            return new GrayImage(g.Width, g.Height, g.Pixels);
        }
    }

    /// <summary>
    /// Serves one model's recorded runs of a document from a given run on, checking each feed against Python's bit for
    /// bit (the detector's and refine net's inputs are exact functions of the image).
    /// </summary>
    private sealed class TraceSession : IModelSession
    {
        private readonly string _dir;
        private readonly List<string> _files;
        private int _next;

        public TraceSession(string dir, string index, string model, int first)
        {
            _dir = dir;
            using var j = JsonDocument.Parse(File.ReadAllText(Path.Combine(_dir, index)));
            _files = [.. j.RootElement.EnumerateArray().Where(e => e.GetProperty("model").GetString() == model).Select(e => e.GetProperty("file").GetString()!)];
            _next = first;
            Name = model;
        }

        public string Name { get; }
        public IReadOnlyList<string> InputNames => [];
        public IReadOnlyList<string> OutputNames => [];
        public int Used { get; private set; }
        public List<string> Mismatches { get; } = [];

        public Tensor[] Run(IReadOnlyList<string>? outputs, IReadOnlyDictionary<string, Tensor> feeds)
        {
            if (_next >= _files.Count) throw new InvalidOperationException($"{Name}: run {_next} was not recorded");
            string file = _files[_next++];
            Used++;
            var rec = Npz.Load(Path.Combine(_dir, file));
            foreach (var (k, want) in rec.Where(kv => kv.Key.StartsWith("in.", StringComparison.Ordinal)))
            {
                if (!feeds.TryGetValue(k[3..], out Tensor? got))
                {
                    Mismatches.Add($"{file} {k}: not fed");
                    continue;
                }

                if (!want.Shape.SequenceEqual(got.Shape))
                {
                    Mismatches.Add($"{file} {k}: shape [{string.Join(",", got.Shape)}] vs [{string.Join(",", want.Shape)}]");
                    continue;
                }

                if (want.Type == ElementType.Float)
                {
                    int bad = 0, at = -1;
                    for (int i = 0; i < want.Length; i++)
                    {
                        if (BitConverter.SingleToInt32Bits(want.Floats[i]) != BitConverter.SingleToInt32Bits(got.Floats[i]) && bad++ == 0) at = i;
                    }

                    if (bad > 0) Mismatches.Add($"{file} {k}: {bad}/{want.Length} floats differ, first {at}: {got.Floats[at]:R} vs {want.Floats[at]:R}");
                }
                else if (!want.Longs.SequenceEqual(got.Longs))
                {
                    Mismatches.Add($"{file} {k}: integers differ");
                }
            }

            return [.. rec.Where(kv => kv.Key.StartsWith("out.", StringComparison.Ordinal)).Select(kv => kv.Value)];
        }
    }

    private static List<Line> Lines(Dictionary<string, NpyArray> a, string prefix)
    {
        float[] c = a[prefix + "centre"].Floats;
        long[] np = a[prefix + "npts"].Longs;
        double[] h = a[prefix + "H"].Doubles;
        double[] s = a[prefix + "score"].Doubles;
        float[] b = a[prefix + "box"].Floats;
        var r = new List<Line>();
        int o = 0;
        for (int i = 0; i < np.Length; i++)
        {
            r.Add(new Line(c[(o * 2)..((o + (int)np[i]) * 2)], h[i], s[i], b[(i * 4)..((i * 4) + 4)]));
            o += (int)np[i];
        }

        return r;
    }

    private static string? DiffLines(string tag, List<Line> want, List<Line> got)
    {
        if (want.Count != got.Count) return $"{tag}: {got.Count} lines, Python {want.Count}";
        for (int i = 0; i < want.Count; i++)
        {
            Line w = want[i], g = got[i];
            if (!w.Centre.AsSpan().SequenceEqual(g.Centre)) return $"{tag}: line {i} centre [{string.Join(",", g.Centre.Take(8))}] vs [{string.Join(",", w.Centre.Take(8))}] ({g.Points} vs {w.Points} pts)";
            if (w.H != g.H) return $"{tag}: line {i} H {g.H:R} vs {w.H:R}";
            if (w.Score != g.Score) return $"{tag}: line {i} score {g.Score:R} vs {w.Score:R}";
            if (!w.Box.AsSpan().SequenceEqual(g.Box)) return $"{tag}: line {i} box [{string.Join(",", g.Box)}] vs [{string.Join(",", w.Box)}]";
        }

        return null;
    }

    private static void Report(string doc, List<string> errors, int calls)
    {
        if (calls == 0) Assert.Skip($"{doc}: no calls recorded");
        Assert.True(errors.Count == 0, $"{doc}: {errors.Count} of {calls} calls differ:\n" + string.Join("\n", errors.Take(25)));
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void DetectorLines(string set, string doc)
    {
        var d = new Doc(set, doc);
        var errors = new List<string>();
        int n = 0;
        foreach (string func in new[] { "detector", "region" })
        {
            foreach (var (m, a) in d.Of(func))
            {
                n++;
                var sess = d.Session("det.onnx", m.GetProperty("det_run").GetInt32());
                var det = new Detector(sess);
                GrayImage g = d.Gray(m.GetProperty("gray").GetString()!);
                List<Line> got = func == "detector" ? det.Run(g)
                    : det.Region(g, [.. m.GetProperty("box").EnumerateArray().Select(v => v.GetDouble())]);
                string tag = $"{func} #{m.GetProperty("seq").GetInt32()}";
                if (sess.Used != m.GetProperty("det_runs").GetInt32()) errors.Add($"{tag}: {sess.Used} det runs, Python {m.GetProperty("det_runs").GetInt32()}");
                errors.AddRange(sess.Mismatches.Select(x => $"{tag}: feed {x}"));
                if (DiffLines(tag, Lines(a, ""), got) is { } e) errors.Add(e);
            }
        }

        Report(doc, errors, n);
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void ColumnSplits(string set, string doc)
    {
        var d = new Doc(set, doc);
        var errors = new List<string>();
        int n = 0;
        foreach (string func in new[] { "split_gutters", "split_aligned", "split_channels" })
        {
            foreach (var (m, a) in d.Of(func))
            {
                n++;
                GrayImage g = d.Gray(m.GetProperty("gray").GetString()!);
                List<Line> input = Lines(a, "in_");
                List<Line> got = func switch
                {
                    "split_gutters" => Detect.SplitGutters(g, input),
                    "split_aligned" => Detect.SplitAligned(g, input),
                    _ => Detect.SplitChannels(g, input),
                };
                if (DiffLines($"{func} #{m.GetProperty("seq").GetInt32()}", Lines(a, "out_"), got) is { } e) errors.Add(e);
            }
        }

        Report(doc, errors, n);
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void RefinedGeometry(string set, string doc)
    {
        var d = new Doc(set, doc);
        var errors = new List<string>();
        int n = 0;
        foreach (var (m, a) in d.Of("refine"))
        {
            n++;
            string tag = $"refine #{m.GetProperty("seq").GetInt32()}";
            var sess = d.Session("refine.onnx", m.GetProperty("ref_run").GetInt32());
            GrayImage g = d.Gray(m.GetProperty("gray").GetString()!);
            float[] c = a["in_centre"].Floats;
            long[] np = a["in_npts"].Longs;
            double[] h = a["in_H"].Doubles;
            var input = new List<(float[], double)>();
            for (int i = 0, o = 0; i < np.Length; o += (int)np[i], i++) input.Add((c[(o * 2)..((o + (int)np[i]) * 2)], h[i]));
            var got = new Refiner(sess).Run(g, input, new CropState());
            errors.AddRange(sess.Mismatches.Select(x => $"{tag}: feed {x}"));
            if (sess.Used != m.GetProperty("ref_runs").GetInt32()) errors.Add($"{tag}: {sess.Used} refine runs, Python {m.GetProperty("ref_runs").GetInt32()}");
            float[] wc = a["out_centre"].Floats;
            double[] wh = a["out_H"].Doubles;
            float[] gc = [.. got.SelectMany(t => t.Centre)];
            if (!wc.AsSpan().SequenceEqual(gc)) errors.Add($"{tag}: centres differ");
            for (int i = 0; i < Math.Min(wh.Length, got.Count); i++)
            {
                if (wh[i] != got[i].H)
                {
                    errors.Add($"{tag}: line {i} H {got[i].H:R} vs {wh[i]:R}");
                    break;
                }
            }
        }

        Report(doc, errors, n);
    }

    private static string Sha(FloatImage f) =>
        Convert.ToHexString(SHA1.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(f.Data.AsSpan(0, f.Width * f.Height))));

    [Theory]
    [MemberData(nameof(Documents))]
    public void LineCrops(string set, string doc)
    {
        var d = new Doc(set, doc);
        var errors = new List<string>();
        int n = 0;
        foreach (string func in new[] { "crop_geo", "crop_geo_hi" })
        {
            foreach (var (m, a) in d.Of(func))
            {
                n++;
                string tag = $"{func} #{m.GetProperty("seq").GetInt32()}";
                GrayImage g = d.Gray(m.GetProperty("gray").GetString()!);
                var state = new CropState { ForceFlip = a["flip"].Bool };
                float[] centre = a["centre"].Floats;
                double h = a["H"].Scalar;
                Crop.Geo geo;
                FloatImage? hi = null;
                if (func == "crop_geo")
                {
                    geo = Crop.CropLineGeo(g, centre, h, state);
                }
                else
                {
                    var (gg, lazy) = Crop.CropLineGeoHi(g, centre, h, m.GetProperty("hi").GetInt32(), state);
                    geo = gg;
                    hi = lazy.Get();
                }

                long[] shape = a["shape"].Longs;
                if (geo.Crop.Height != shape[0] || geo.Crop.Width != shape[1]) { errors.Add($"{tag}: crop {geo.Crop.Width}x{geo.Crop.Height} vs {shape[1]}x{shape[0]}"); continue; }
                if (geo.X0 != a["x0"].Scalar || geo.Sx != a["sx"].Scalar) errors.Add($"{tag}: x0/sx {geo.X0:R}/{geo.Sx:R} vs {a["x0"].Scalar:R}/{a["sx"].Scalar:R}");
                if (state.CandLog.Count != 1 || state.CandLog[0] != a["cand"].Bool) errors.Add($"{tag}: candidate flag");
                if (Sha(geo.Crop) != Convert.ToHexString(a["sha"].Bytes))
                {
                    string detail = "";
                    if (a.TryGetValue("crop", out NpyArray? full))
                    {
                        float[] w = full.Floats;
                        int bad = 0, at = -1;
                        for (int i = 0; i < w.Length; i++) if (w[i] != geo.Crop.Data[i] && bad++ == 0) at = i;
                        detail = $" ({bad}/{w.Length} differ, first {at}: {geo.Crop.Data[at]:R} vs {w[at]:R})";
                    }

                    errors.Add($"{tag}: crop bytes differ{detail}");
                }

                if (hi is not null)
                {
                    long[] hs = a["hi_shape"].Longs;
                    if (hi.Height != hs[0] || hi.Width != hs[1] || Sha(hi) != Convert.ToHexString(a["hi_sha"].Bytes)) errors.Add($"{tag}: hi crop differs");
                }
            }
        }

        foreach (var (m, a) in d.Of("ink_map"))
        {
            n++;
            NpyArray s = a["strip"];
            var state = new CropState { ForceFlip = m.GetProperty("flip").GetBoolean() };
            FloatImage got = Crop.InkMap(new GrayImage(s.Cols, s.Rows, s.Bytes), state);
            if (!a["out"].Floats.AsSpan().SequenceEqual(got.Data)) errors.Add($"ink_map #{m.GetProperty("seq").GetInt32()}: differs");
        }

        Report(doc, errors, n);
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void RulesDeskewMathPieces(string set, string doc)
    {
        var d = new Doc(set, doc);
        var errors = new List<string>();
        int n = 0;
        foreach (var (m, a) in d.Of("find_rules"))
        {
            n++;
            string tag = $"find_rules #{m.GetProperty("seq").GetInt32()}";
            GrayImage g = d.Gray(m.GetProperty("gray").GetString()!);
            float[] sb = a["seg_boxes"].Floats;
            List<float[]>? boxes = m.GetProperty("seg_none").GetBoolean() ? null : [.. Enumerable.Range(0, sb.Length / 4).Select(i => sb[(i * 4)..((i * 4) + 4)])];
            var (hr, vr) = Rules.FindRules(g, m.GetProperty("unit").GetDouble(), boxes);
            if (!a["hr"].Floats.AsSpan().SequenceEqual([.. hr.SelectMany(r => r)])) errors.Add($"{tag}: horizontal rules differ ({hr.Count} vs {a["hr"].Rows})");
            if (!a["vr"].Floats.AsSpan().SequenceEqual([.. vr.SelectMany(r => r)])) errors.Add($"{tag}: vertical rules differ ({vr.Count} vs {a["vr"].Rows})");
        }

        foreach (var (m, _) in d.Of("deskew"))
        {
            n++;
            string tag = $"deskew #{m.GetProperty("seq").GetInt32()}";
            var (outG, ang) = PageOps.Deskew(d.Gray(m.GetProperty("gray").GetString()!));
            double want = m.GetProperty("angle").GetDouble();
            if (ang != want) errors.Add($"{tag}: angle {ang:R} vs {want:R}");
            else if (ang != 0 && !outG.Pixels.AsSpan().SequenceEqual(d.Gray(m.GetProperty("out").GetString()!).Pixels)) errors.Add($"{tag}: deskewed image differs");
        }

        foreach (var (m, a) in d.Of("math_pieces"))
        {
            n++;
            NpyArray ink = a["ink"];
            var lines = m.GetProperty("lines").EnumerateArray().Select(l => l.EnumerateArray().Select(v => v.GetDouble()).ToArray()).Select(v => (v[0], v[1], v[2], v[3])).ToList();
            var got = PageOps.MathPieces(new FloatImage(ink.Cols, ink.Rows, ink.Floats), lines);
            var want = m.GetProperty("pieces").EnumerateArray().Select(p => p.EnumerateArray().Select(v => v.GetInt32()).ToArray()).Select(v => (v[0], v[1], v[2], v[3])).ToList();
            if (!want.SequenceEqual(got)) errors.Add($"math_pieces #{m.GetProperty("seq").GetInt32()}: {string.Join(" ", got)} vs {string.Join(" ", want)}");
        }

        Report(doc, errors, n);
    }
}

/// <summary>The numpy behaviours Detection/NpDet.cs reproduces, against numpy itself (dump_detection_synth.py).</summary>
public class DetectionNumpyTests
{
    private static Dictionary<string, NpyArray> Load() => NpzRaw.Load(TestData.RequireFixture(Path.Combine("detection_numpy", "numpy.npz")));

    [Fact]
    public void ExpFloat32()
    {
        var a = Load();
        float[] x = a["exp_x"].Floats, y = a["exp_y"].Floats;
        int bad = 0, at = -1;
        for (int i = 0; i < x.Length; i++)
        {
            float g = NpDet.ExpF(x[i]);
            if (BitConverter.SingleToInt32Bits(g) != BitConverter.SingleToInt32Bits(y[i]) && bad++ == 0) at = i;
        }

        Assert.True(bad == 0, $"{bad}/{x.Length} differ, first exp({(at >= 0 ? x[at] : 0):R}) = {(at >= 0 ? NpDet.ExpF(x[at]) : 0):R} vs {(at >= 0 ? y[at] : 0):R}");
    }

    [Fact]
    public void InterpArangeChoice()
    {
        var a = Load();
        double[] xp = a["interp_xp"].Doubles, fp = a["interp_fp"].Doubles, q = a["interp_q"].Doubles;
        Assert.Equal(a["interp_y"].Doubles, NpDet.Interp(q, xp, fp));
        double[] one = a["interp_one"].Doubles;
        for (int i = 0, k = 0; i < q.Length; i += 7, k++)
        {
            int g = 0;
            Assert.Equal(one[k], NpDet.Interp(q[i], xp, fp, ref g, []));
        }

        for (int k = 0; a.ContainsKey($"arange{k}"); k++)
        {
            double[] args = a[$"arange{k}_args"].Doubles;
            Assert.Equal(a[$"arange{k}"].Doubles, NpDet.Arange(args[0], args[1], args[2]));
        }

        foreach (string key in a.Keys.Where(k => k.StartsWith("choice", StringComparison.Ordinal)))
        {
            long n = long.Parse(key[6..]);
            long[] got = NpDet.ChoiceSeed0(n, 100_000);
            Array.Sort(got);
            Assert.Equal(a[key].Longs, got);
        }
    }
}
