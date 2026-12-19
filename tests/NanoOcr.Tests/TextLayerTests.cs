using System.Text;
using System.Text.Json;
using NanoOcr.Pdf;

namespace NanoOcr.Tests;

/// <summary>
/// The PDF text layer against Python (tools/reference/dump_text.py): every page of every corpus PDF and of their
/// rotated variants — the rendered bitmap, the characters and every per-page field of <c>pdfpage.load_page</c>,
/// <c>turn</c> by 1-3 quarters, <c>textlines.words</c> / <c>segments</c>, <c>page_from_pdf</c>'s text-layer helpers in its
/// order, and <c>shrike.extract.extract_page</c>; plus 400 synthetic character layers for the branches the corpus does
/// not reach. Everything is compared exactly: floats bit for bit (same pdfium binary, same float64 / float32 arithmetic).
/// </summary>
public class TextLayerTests
{
    public static TheoryData<string> Pages()
    {
        string? root = TestData.Fixtures is null ? null : Path.Combine(TestData.Fixtures, "text");
        if (root is null || !Directory.Exists(root)) return new TheoryData<string>(["none"]);
        var pages = Directory.GetDirectories(root).Where(d => Path.GetFileName(d) != "docs")
            .SelectMany(d => Directory.GetDirectories(d).Select(p => $"{Path.GetFileName(d)}/{Path.GetFileName(p)}")).Order();
        return new TheoryData<string>(pages);
    }

    private static string Doc(string name)
    {
        string inDocs = Path.Combine(TestData.RequireFixture("text/docs"), name + ".pdf");
        return File.Exists(inDocs) ? inDocs : TestData.RequireDocument(name + ".pdf");
    }

    private static (string Dir, string Pdf, int Index) Page(string id)
    {
        if (id == "none") TestData.RequireFixture("text/vocab.json");
        string dir = TestData.RequireFixture("text/" + id);
        string[] parts = id.Split('/');
        return (dir, Doc(parts[0]), int.Parse(parts[1][1..]));
    }

    /// <summary>render.VOCAB answered from the recorded queries; an unrecorded query fails the test.</summary>
    private sealed class RecordedVocab : IReadOnlySet<string>
    {
        private readonly Dictionary<string, bool> _q = [];

        public RecordedVocab(JsonElement rows)
        {
            foreach (JsonElement r in rows.EnumerateArray()) _q[Str(r[0])] = r[1].GetBoolean();
        }

        public bool Contains(string item) =>
            _q.TryGetValue(item, out bool v) ? v : throw new InvalidOperationException($"unrecorded vocabulary query '{item}'");

        public int Count => 1;
        public IEnumerator<string> GetEnumerator() => throw new NotSupportedException();
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
        public bool IsProperSubsetOf(IEnumerable<string> other) => throw new NotSupportedException();
        public bool IsProperSupersetOf(IEnumerable<string> other) => throw new NotSupportedException();
        public bool IsSubsetOf(IEnumerable<string> other) => throw new NotSupportedException();
        public bool IsSupersetOf(IEnumerable<string> other) => throw new NotSupportedException();
        public bool Overlaps(IEnumerable<string> other) => throw new NotSupportedException();
        public bool SetEquals(IEnumerable<string> other) => throw new NotSupportedException();
    }

    private static readonly Lazy<RecordedVocab> Vocab = new(() =>
        new RecordedVocab(Json(TestData.RequireFixture("text/vocab.json"))));

    private static JsonElement Json(string path) => JsonDocument.Parse(File.ReadAllText(path)).RootElement;

    // ------------------------------------------------------------------------------------------------ comparisons
    internal static string Str(JsonElement cps)
    {
        var sb = new StringBuilder();
        foreach (JsonElement e in cps.EnumerateArray())
        {
            int c = e.GetInt32();
            if (c <= 0xFFFF) sb.Append((char)c);
            else sb.Append(char.ConvertFromUtf32(c));
        }

        return sb.ToString();
    }

    private static List<string> Strs(JsonElement a) => [.. a.EnumerateArray().Select(Str)];

    private static double D(JsonElement e) => e.ValueKind == JsonValueKind.Null ? double.NaN : e.GetDouble();

    private sealed class Diffs(string where)
    {
        public readonly List<string> Items = [];

        public void Eq<T>(string what, T want, T got)
        {
            if (!EqualityComparer<T>.Default.Equals(want, got)) Items.Add($"{where} {what}: want {want}, got {got}");
        }

        public void F(string what, double want, double got)
        {
            if (!(want.Equals(got) || (double.IsNaN(want) && double.IsNaN(got)))) Items.Add($"{where} {what}: want {want:R}, got {got:R}");
        }

        public void Rows(string what, JsonElement want, IReadOnlyList<float[]> got)
        {
            Eq(what + ".len", want.GetArrayLength(), got.Count);
            int i = 0;
            foreach (JsonElement r in want.EnumerateArray())
            {
                if (i >= got.Count) break;
                int k = 0;
                foreach (JsonElement v in r.EnumerateArray()) F($"{what}[{i}][{k}]", D(v), got[i][k++]);
                i++;
            }
        }

        public void Vec<T>(string what, JsonElement want, IReadOnlyList<T> got, Func<JsonElement, T> read)
        {
            Eq(what + ".len", want.GetArrayLength(), got.Count);
            int i = 0;
            foreach (JsonElement v in want.EnumerateArray())
            {
                if (i >= got.Count) break;
                Eq($"{what}[{i}]", read(v), got[i]);
                i++;
            }
        }

        public void Floats(string what, JsonElement want, IReadOnlyList<float> got)
        {
            Eq(what + ".len", want.GetArrayLength(), got.Count);
            int i = 0;
            foreach (JsonElement v in want.EnumerateArray())
            {
                if (i >= got.Count) break;
                F($"{what}[{i}]", D(v), got[i]);
                i++;
            }
        }

        public void Check() => Assert.True(Items.Count == 0, $"{Items.Count} differences:\n" + string.Join("\n", Items.Take(40)));
    }

    private static void CompareChars(Diffs d, JsonElement w, Chars c)
    {
        d.Vec("text", w.GetProperty("text"), c.Text, Str);
        d.Rows("loose", w.GetProperty("loose"), c.Loose);
        d.Rows("tight", w.GetProperty("tight"), c.Tight);
        d.Floats("size", w.GetProperty("size"), c.Size);
        d.Vec("quarter", w.GetProperty("quarter"), c.Quarter.Select(q => (int)q).ToList(), e => e.GetInt32());
        d.Vec("generated", w.GetProperty("generated"), c.Generated, e => e.GetBoolean());
        d.Vec("weight", w.GetProperty("weight"), c.Weight.Select(q => (int)q).ToList(), e => e.GetInt32());
        d.Vec("invisible", w.GetProperty("invisible"), c.Invisible, e => e.GetBoolean());
        d.Eq("unmapped", w.GetProperty("unmapped").GetInt32(), c.Unmapped);
        d.Eq("unmapped_math", w.GetProperty("unmapped_math").GetInt32(), c.UnmappedMath);
        d.Vec("font", w.GetProperty("font"), c.Font, Str);
        d.Vec("flags", w.GetProperty("flags"), c.Flags, e => e.GetInt32());
        d.Rows("origin", w.GetProperty("origin"), c.Origin);
        d.Vec("fill", w.GetProperty("fill"), c.Fill, e => e.GetInt32());
    }

    private static void ComparePage(Diffs d, JsonElement w, RenderedPage p, bool gray = true)
    {
        d.Eq("h", w.GetProperty("h").GetInt32(), p.Gray.Height);
        d.Eq("w", w.GetProperty("w").GetInt32(), p.Gray.Width);
        d.F("scale", w.GetProperty("scale").GetDouble(), p.Scale);
        d.Eq("rotation", w.GetProperty("rotation").GetInt32(), p.Rotation);
        d.F("image_area", w.GetProperty("image_area").GetDouble(), p.ImageArea);
        JsonElement ib = w.GetProperty("image_box");
        d.Eq("image_box null", ib.ValueKind == JsonValueKind.Null, p.ImageBox is null);
        if (ib.ValueKind != JsonValueKind.Null && p.ImageBox is not null)
            for (int k = 0; k < 4; k++) d.F($"image_box[{k}]", ib[k].GetDouble(), p.ImageBox[k]);
        JsonElement ibs = w.GetProperty("image_boxes");
        d.Eq("image_boxes.len", ibs.GetArrayLength(), p.ImageBoxes.Count);
        for (int i = 0; i < Math.Min(ibs.GetArrayLength(), p.ImageBoxes.Count); i++)
            for (int k = 0; k < 4; k++) d.F($"image_boxes[{i}][{k}]", ibs[i][k].GetDouble(), p.ImageBoxes[i][k]);
        d.Rows("rules", w.GetProperty("rules"), p.Rules);
        d.Vec("rule_fill", w.GetProperty("rule_fill"), p.RuleFill, e => e.GetInt32());
        d.Rows("vrules", w.GetProperty("vrules"), p.VRules);
        d.Vec("vrule_fill", w.GetProperty("vrule_fill"), p.VRuleFill, e => e.GetInt32());
        d.Eq("turned", w.GetProperty("turned").GetInt32(), p.Turned);
        JsonElement cb = w.GetProperty("checkboxes");
        d.Eq("checkboxes.len", cb.GetArrayLength(), p.Checkboxes.Count);
        for (int i = 0; i < Math.Min(cb.GetArrayLength(), p.Checkboxes.Count); i++)
        {
            Checkbox c = p.Checkboxes[i];
            double[] got = [c.X0, c.Y0, c.X1, c.Y1];
            for (int k = 0; k < 4; k++) d.F($"checkboxes[{i}][{k}]", cb[i][k].GetDouble(), got[k]);
            JsonElement st = cb[i][4];
            d.Eq($"checkboxes[{i}].state", st.ValueKind == JsonValueKind.Null ? (bool?)null : st.GetBoolean(), c.State);
        }

        CompareChars(d, w.GetProperty("chars"), p.Chars);
    }

    private static void CompareWords(Diffs d, string what, JsonElement w, IReadOnlyList<TextLines.Word> got)
    {
        d.Eq(what + ".len", w.GetArrayLength(), got.Count);
        int i = 0;
        foreach (JsonElement e in w.EnumerateArray())
        {
            if (i >= got.Count) break;
            TextLines.Word g = got[i];
            string p = $"{what}[{i}]";
            d.Eq(p + ".text", Str(e.GetProperty("text")), g.Text);
            d.Rows(p + ".box", JsonDocument.Parse($"[{e.GetProperty("box").GetRawText()}]").RootElement, [g.Box]);
            d.Rows(p + ".loose", JsonDocument.Parse($"[{e.GetProperty("loose").GetRawText()}]").RootElement, [g.Loose]);
            d.F(p + ".size", e.GetProperty("size").GetDouble(), g.Size);
            d.F(p + ".bold", e.GetProperty("bold").GetDouble(), g.Bold);
            d.Eq(p + ".quarter", e.GetProperty("quarter").GetInt32(), g.Quarter);
            d.Vec(p + ".chars", e.GetProperty("chars"), g.Chars, x => x.GetInt32());
            i++;
        }
    }

    private static void CompareSegments(Diffs d, string what, JsonElement w, IReadOnlyList<TextLines.Segment> got)
    {
        d.Eq(what + ".len", w.GetArrayLength(), got.Count);
        int i = 0;
        foreach (JsonElement e in w.EnumerateArray())
        {
            if (i >= got.Count) break;
            TextLines.Segment g = got[i];
            string p = $"{what}[{i}]";
            d.Eq(p + ".text", Str(e.GetProperty("text")), g.Text);
            d.Rows(p + ".box", JsonDocument.Parse($"[{e.GetProperty("box").GetRawText()}]").RootElement, [g.Box]);
            d.Rows(p + ".loose", JsonDocument.Parse($"[{e.GetProperty("loose").GetRawText()}]").RootElement, [g.Loose]);
            d.F(p + ".size", e.GetProperty("size").GetDouble(), g.Size);
            d.F(p + ".bold", e.GetProperty("bold").GetDouble(), g.Bold);
            d.Eq(p + ".quarter", e.GetProperty("quarter").GetInt32(), g.Quarter);
            d.Eq(p + ".line", e.GetProperty("line").GetInt32(), g.Line);
            CompareWords(d, p + ".words", e.GetProperty("words"), g.Words);
            i++;
        }
    }

    private static RenderedPage Load(string pdf, int index)
    {
        using PdfDocument doc = PdfDocument.Open(pdf, freshLibrary: true);
        return PdfPage.LoadPage(doc, index);
    }

    // ------------------------------------------------------------------------------------------------ tests
    [Theory]
    [MemberData(nameof(Pages))]
    public void LoadPageMatchesPython(string id)
    {
        (string dir, string pdf, int index) = Page(id);
        RenderedPage pg = Load(pdf, index);
        JsonElement want = Json(Path.Combine(dir, "page.json"));
        var d = new Diffs(id);
        ComparePage(d, want, pg);
        d.F("page_size.w", want.GetProperty("page_size")[0].GetDouble(), pg.PageSize.Width);
        d.F("page_size.h", want.GetProperty("page_size")[1].GetDouble(), pg.PageSize.Height);
        byte[] gray = File.ReadAllBytes(Path.Combine(dir, "gray.bin"));
        d.Eq("gray.bytes", gray.Length, pg.Gray.Width * pg.Gray.Height);
        if (gray.Length == pg.Gray.Width * pg.Gray.Height)
        {
            int bad = 0;
            for (int i = 0; i < gray.Length; i++) if (gray[i] != pg.Gray.Pixels[i]) bad++;
            d.Eq("gray differing pixels", 0, bad);
        }

        d.Check();
    }

    [Theory]
    [MemberData(nameof(Pages))]
    public void TurnWordsAndSegmentsMatchPython(string id)
    {
        (string dir, string pdf, int index) = Page(id);
        RenderedPage pg = Load(pdf, index);
        var d = new Diffs(id);
        for (int k = 1; k <= 3; k++)
        {
            JsonElement want = Json(Path.Combine(dir, $"turn{k}.json"));
            RenderedPage t = PdfPage.Turn(pg, k);
            var dk = new Diffs($"{id} turn{k}");
            ComparePage(dk, want, t);
            List<TextLines.Word> ws = TextLines.Words(t.Chars);
            CompareWords(dk, "words", want.GetProperty("words"), ws);
            CompareSegments(dk, "segments", want.GetProperty("segments"), TextLines.Segments(ws));
            d.Items.AddRange(dk.Items);
            // the turned image is np.rot90 of the rendered one
            byte[] gray = File.ReadAllBytes(Path.Combine(dir, "gray.bin"));
            GrayImage0Check(d, k, gray, pg, t);
        }

        d.Check();
    }

    private static void GrayImage0Check(Diffs d, int k, byte[] gray, RenderedPage pg, RenderedPage t)
    {
        int H = pg.Gray.Height, W = pg.Gray.Width;
        for (int y = 0; y < t.Gray.Height; y += 97)
        for (int x = 0; x < t.Gray.Width; x += 89)
        {
            // np.rot90 (counter-clockwise k quarters): out[y, x]
            (int sy, int sx) = k switch { 1 => (x, W - 1 - y), 2 => (H - 1 - y, W - 1 - x), _ => (H - 1 - x, y) };
            if (gray[sy * W + sx] != t.Gray.Pixels[y * t.Gray.Width + x]) { d.Items.Add($"rot90 k={k} pixel ({x},{y})"); return; }
        }
    }

    [Theory]
    [MemberData(nameof(Pages))]
    public void LayerStepsMatchPython(string id)
    {
        (string dir, string pdf, int index) = Page(id);
        JsonElement want = Json(Path.Combine(dir, "layer.json"));
        RenderedPage pg = Load(pdf, index);
        Chars ch = pg.Chars;
        var d = new Diffs(id);
        Render.Vocab = Vocab.Value;
        try
        {
            if (ch.Font.Count > 0) LayerFixes.CmexDelimiters(ch);
            JsonElement w = want.GetProperty("after_cmex");
            d.Vec("cmex.text", w.GetProperty("text"), ch.Text, Str);
            d.Vec("cmex.invisible", w.GetProperty("invisible"), ch.Invisible, e => e.GetBoolean());
            d.Rows("cmex.tight", w.GetProperty("tight"), ch.Tight);
            d.Rows("cmex.loose", w.GetProperty("loose"), ch.Loose);
            List<int> od = LayerFixes.OverlayDups(ch);
            d.Vec("overlay", want.GetProperty("overlay"), od, e => e.GetInt32());
            foreach (int i in od) ch.Invisible[i] = true;
            LayerFixes.LayerGlyphFixes(ch);
            w = want.GetProperty("after_glyph_fixes");
            d.Vec("glyph.text", w.GetProperty("text"), ch.Text, Str);
            d.Vec("glyph.invisible", w.GetProperty("invisible"), ch.Invisible, e => e.GetBoolean());
            d.Vec("glyph.absorbed", w.GetProperty("absorbed"), (ch.Absorbed ?? []).Order().ToList(), e => e.GetInt32());
            LayerFixes.PuaSymbols(ch);
            LayerFixes.LigatureCodes(ch);
            d.Vec("lig.text", want.GetProperty("after_lig"), ch.Text, Str);
            ch.InkSp = LayerFixes.InkArtefactSpaces(ch, pg.Gray);
            d.Vec("ink_sp", want.GetProperty("ink_sp"), ch.InkSp.Order().ToList(), e => e.GetInt32());
            List<int> vis = [.. Enumerable.Range(0, ch.Count).Where(i => !ch.Invisible[i] && !Core.PyUnicode.IsSpace(ch.Text[i]))];
            d.Eq("reads_rightwards", want.GetProperty("reads_rightwards").GetBoolean(), LayerFixes.ReadsRightwards(ch, vis));
            int k = LayerFixes.UprightTurn(ch, vis);
            d.Eq("upright", want.GetProperty("upright").GetInt32(), k);
            d.Vec("quarter_after_upright", want.GetProperty("quarter_after_upright"), ch.Quarter.Select(q => (int)q).ToList(), e => e.GetInt32());
            if (k != 0)
            {
                pg = PdfPage.Turn(pg, k);
                ch = pg.Chars;
                ComparePage(d, want.GetProperty("turned"), pg);
            }

            List<TextLines.Word> ws = TextLines.Words(ch);
            CompareWords(d, "words", want.GetProperty("words"), ws);
            List<TextLines.Segment> segs = TextLines.Segments(ws);
            CompareSegments(d, "segments", want.GetProperty("segments"), segs);
            LayerFixes.DroppedLigatures(segs, ch);
            CompareSegments(d, "segments_lig", want.GetProperty("segments_lig"), segs);
            d.Eq("side", want.GetProperty("side").GetInt32(), LayerFixes.SideTurn(ch, vis));
            List<int> mi = ch.Font.Count > 0
                ? [.. Enumerable.Range(0, ch.Count).Where(i => LayerFixes.IsMathFont(ch.Font[i]) && !Core.PyUnicode.IsSpace(ch.Text[i]))]
                : [];
            d.Vec("math_font_chars", want.GetProperty("math_font_chars"), mi, e => e.GetInt32());
            List<int> wd2 = [.. Enumerable.Range(0, ch.Count).Where(i => ch.Font.Count > 0 && LayerFixes.IsWd2Font(ch.Font[i]))];
            d.Vec("wd2", want.GetProperty("wd2"), wd2, e => e.GetInt32());
        }
        finally
        {
            Render.Vocab = null;
        }

        d.Check();
    }

    [Theory]
    [MemberData(nameof(Pages))]
    public void ShrikeExtractMatchesPython(string id)
    {
        (string dir, string pdf, int index) = Page(id);
        JsonElement want = Json(Path.Combine(dir, "shrike.json"));
        ShrikePage got;
        using (PdfDocument doc = PdfDocument.Open(pdf))
            got = ShrikeExtract.ExtractPage(doc, index);
        var d = new Diffs(id);
        CompareShrike(d, want, got);
        // the raw path (answers kept by load_page) gives the same page
        using (PdfDocument doc = PdfDocument.Open(pdf, freshLibrary: true))
        {
            RenderedPage pg = PdfPage.LoadPage(doc, index, keepShrikeRaw: true);
            Assert.NotNull(pg.Chars.ShrikeRaw);
            var dr = new Diffs(id + " raw");
            CompareShrike(dr, want, ShrikeExtract.ExtractPage(pg.Chars.ShrikeRaw!));
            d.Items.AddRange(dr.Items);
        }

        d.Check();
    }

    private static void CompareShrike(Diffs d, JsonElement want, ShrikePage got)
    {
        JsonElement ws = want.GetProperty("words");
        d.Eq("words.len", ws.GetArrayLength(), got.Words.Count);
        for (int i = 0; i < Math.Min(ws.GetArrayLength(), got.Words.Count); i++)
        {
            JsonElement e = ws[i];
            ShrikeWord g = got.Words[i];
            string p = $"word[{i}]";
            d.Eq(p + ".text", Str(e.GetProperty("text")), g.Text);
            d.F(p + ".x0", e.GetProperty("x0").GetDouble(), g.X0);
            d.F(p + ".y0", e.GetProperty("y0").GetDouble(), g.Y0);
            d.F(p + ".x1", e.GetProperty("x1").GetDouble(), g.X1);
            d.F(p + ".y1", e.GetProperty("y1").GetDouble(), g.Y1);
            d.F(p + ".size", e.GetProperty("size").GetDouble(), g.Size);
            d.Eq(p + ".color", (e.GetProperty("color")[0].GetInt32(), e.GetProperty("color")[1].GetInt32(), e.GetProperty("color")[2].GetInt32()), g.Color);
            d.Eq(p + ".line", e.GetProperty("line").GetInt32(), g.Line);
            d.Eq(p + ".link", e.GetProperty("link").GetBoolean(), g.Link);
            d.Eq(p + ".invisible", e.GetProperty("invisible").GetBoolean(), g.Invisible);
            d.Eq(p + ".glue_left", e.TryGetProperty("glue_left", out JsonElement gl) ? gl.GetBoolean() : false, g.GlueLeft);
            d.Eq(p + ".glue_right", e.TryGetProperty("glue_right", out JsonElement gr) ? gr.GetBoolean() : false, g.GlueRight);
            JsonElement cs = e.GetProperty("chars");
            d.Eq(p + ".chars.len", cs.GetArrayLength(), g.Chars.Count);
            for (int k = 0; k < Math.Min(cs.GetArrayLength(), g.Chars.Count); k++)
            {
                d.F($"{p}.chars[{k}].x0", cs[k][0].GetDouble(), g.Chars[k].X0);
                d.F($"{p}.chars[{k}].x1", cs[k][1].GetDouble(), g.Chars[k].X1);
            }
        }

        JsonElement rs = want.GetProperty("rules");
        d.Eq("rules.len", rs.GetArrayLength(), got.Rules.Count);
        for (int i = 0; i < Math.Min(rs.GetArrayLength(), got.Rules.Count); i++)
        {
            JsonElement e = rs[i];
            ShrikeRule g = got.Rules[i];
            string p = $"rule[{i}]";
            d.F(p + ".x0", e.GetProperty("x0").GetDouble(), g.X0);
            d.F(p + ".y0", e.GetProperty("y0").GetDouble(), g.Y0);
            d.F(p + ".x1", e.GetProperty("x1").GetDouble(), g.X1);
            d.F(p + ".y1", e.GetProperty("y1").GetDouble(), g.Y1);
            d.F(p + ".thick", e.GetProperty("thick").GetDouble(), g.Thick);
            d.Eq(p + ".color", (e.GetProperty("color")[0].GetInt32(), e.GetProperty("color")[1].GetInt32(), e.GetProperty("color")[2].GetInt32()), g.Color);
            d.Eq(p + ".kind", e.GetProperty("kind").GetString(), g.Kind);
            d.Eq(p + ".dash", e.GetProperty("dash").GetInt32(), g.Dash);
        }

        d.F("wh.w", want.GetProperty("wh")[0].GetDouble(), got.Width);
        d.F("wh.h", want.GetProperty("wh")[1].GetDouble(), got.Height);
        JsonElement im = want.GetProperty("images");
        d.Eq("images.len", im.GetArrayLength(), got.Images.Count);
        for (int i = 0; i < Math.Min(im.GetArrayLength(), got.Images.Count); i++)
            for (int k = 0; k < 4; k++) d.F($"images[{i}][{k}]", im[i][k].GetDouble(), k switch { 0 => got.Images[i].X0, 1 => got.Images[i].Y0, 2 => got.Images[i].X1, _ => got.Images[i].Y1 });
        d.Eq("n_visible_chars", want.GetProperty("n_visible_chars").GetInt32(), got.NVisibleChars);
    }

    // ------------------------------------------------------------------------------------------------ synthetic layers
    private static Chars ReadChars(JsonElement w)
    {
        float[][] Rows(JsonElement a) => [.. a.EnumerateArray().Select(r => r.EnumerateArray().Select(v => (float)D(v)).ToArray())];
        return new Chars
        {
            Text = Strs(w.GetProperty("text")), Loose = Rows(w.GetProperty("loose")), Tight = Rows(w.GetProperty("tight")),
            Size = [.. w.GetProperty("size").EnumerateArray().Select(v => (float)v.GetDouble())],
            Quarter = [.. w.GetProperty("quarter").EnumerateArray().Select(v => (sbyte)v.GetInt32())],
            Generated = [.. w.GetProperty("generated").EnumerateArray().Select(v => v.GetBoolean())],
            Weight = [.. w.GetProperty("weight").EnumerateArray().Select(v => (short)v.GetInt32())],
            Invisible = [.. w.GetProperty("invisible").EnumerateArray().Select(v => v.GetBoolean())],
            Unmapped = w.GetProperty("unmapped").GetInt32(), UnmappedMath = w.GetProperty("unmapped_math").GetInt32(),
            Font = Strs(w.GetProperty("font")), Flags = [.. w.GetProperty("flags").EnumerateArray().Select(v => v.GetInt32())],
            Origin = Rows(w.GetProperty("origin")), Fill = [.. w.GetProperty("fill").EnumerateArray().Select(v => v.GetInt32())],
        };
    }

    [Fact]
    public void SyntheticLayersMatchPython()
    {
        JsonElement cases = Json(TestData.RequireFixture("text/synthetic.json"));
        Render.Vocab = Vocab.Value;
        var d = new Diffs("synthetic");
        try
        {
            int n = 0;
            foreach (JsonElement c in cases.EnumerateArray())
            {
                var dc = new Diffs($"synthetic[{n++}]");
                JsonElement input = c.GetProperty("input");
                Chars ch = ReadChars(input);
                LayerFixes.CmexDelimiters(ch);
                JsonElement w = c.GetProperty("cmex");
                dc.Vec("cmex.text", w.GetProperty("text"), ch.Text, Str);
                dc.Vec("cmex.invisible", w.GetProperty("invisible"), ch.Invisible, e => e.GetBoolean());
                dc.Rows("cmex.tight", w.GetProperty("tight"), ch.Tight);
                dc.Rows("cmex.loose", w.GetProperty("loose"), ch.Loose);
                ch = ReadChars(input);
                dc.Vec("overlay", c.GetProperty("overlay"), LayerFixes.OverlayDups(ch), e => e.GetInt32());
                Chars g = ReadChars(input);
                LayerFixes.LayerGlyphFixes(g);
                w = c.GetProperty("glyph_fixes");
                dc.Vec("glyph.text", w.GetProperty("text"), g.Text, Str);
                dc.Vec("glyph.invisible", w.GetProperty("invisible"), g.Invisible, e => e.GetBoolean());
                dc.Vec("glyph.absorbed", w.GetProperty("absorbed"), (g.Absorbed ?? []).Order().ToList(), e => e.GetInt32());
                g = ReadChars(input);
                LayerFixes.PuaSymbols(g);
                dc.Vec("pua", c.GetProperty("pua"), g.Text, Str);
                g = ReadChars(input);
                LayerFixes.LigatureCodes(g);
                dc.Vec("ligcodes", c.GetProperty("ligcodes"), g.Text, Str);
                List<int> vis = [.. Enumerable.Range(0, ch.Count).Where(i => !ch.Invisible[i] && !Core.PyUnicode.IsSpace(ch.Text[i]))];
                g = ReadChars(input);
                dc.Eq("reads_rightwards", c.GetProperty("reads_rightwards").GetBoolean(), LayerFixes.ReadsRightwards(g, vis));
                dc.Eq("upright", c.GetProperty("upright").GetInt32(), LayerFixes.UprightTurn(g, vis));
                dc.Vec("upright_quarter", c.GetProperty("upright_quarter"), g.Quarter.Select(q => (int)q).ToList(), e => e.GetInt32());
                dc.Eq("side", c.GetProperty("side").GetInt32(), LayerFixes.SideTurn(ch, vis));
                if (c.TryGetProperty("gray", out JsonElement gj))
                {
                    var gray = new Imaging.GrayImage(gj.GetProperty("w").GetInt32(), gj.GetProperty("h").GetInt32(),
                        Convert.FromBase64String(gj.GetProperty("b64").GetString()!));
                    dc.Vec("ink_sp_page", c.GetProperty("ink_sp_page"), LayerFixes.InkArtefactSpaces(ch, gray).Order().ToList(), e => e.GetInt32());
                }

                if (c.TryGetProperty("ink_sp", out JsonElement ink)) ch.InkSp = [.. ink.EnumerateArray().Select(e => e.GetInt32())];
                bool[]? keep = c.TryGetProperty("keep", out JsonElement kp) ? [.. kp.EnumerateArray().Select(e => e.GetBoolean())] : null;
                List<TextLines.Word> ws = TextLines.Words(ch, keep);
                CompareWords(dc, "words", c.GetProperty("words"), ws);
                List<TextLines.Segment> segs = TextLines.Segments(ws);
                CompareSegments(dc, "segments", c.GetProperty("segments"), segs);
                LayerFixes.DroppedLigatures(segs, ch);
                CompareSegments(dc, "segments_lig", c.GetProperty("segments_lig"), segs);
                LayerFixes.LayerGlyphFixes(ch);   // the absorbed accents carry on into the words
                CompareWords(dc, "words_fixed", c.GetProperty("words_fixed"), TextLines.Words(ch));
                d.Items.AddRange(dc.Items);
            }
        }
        finally
        {
            Render.Vocab = null;
        }

        d.Check();
    }

    [Fact]
    public void HypotAndQuarterMatchCPythonOnRandomDirections()
    {
        JsonElement pts = Json(TestData.RequireFixture("text/math.json"));
        int bad = 0;
        foreach (JsonElement p in pts.EnumerateArray())
        {
            double x = p[0].GetDouble(), y = p[1].GetDouble();
            if (PyMathFn.Hypot(x, y) != p[2].GetDouble()) bad++;
            if (PdfPage.Quarter(x, y) != p[3].GetInt32()) bad++;
            if (PyMathFn.Mod(PyMathFn.Degrees(Math.Atan2(y, x)), 360.0) != p[4].GetDouble()) bad++;
        }

        Assert.Equal(0, bad);
    }

    [Fact]
    public void HypotAndModMatchCPython()
    {
        // values whose libm / naive results differ from CPython's vector_norm in the last bit are the point
        Assert.Equal(5.0, PyMathFn.Hypot(3, 4));
        Assert.Equal(0.0, PyMathFn.Hypot(0, -0.0));
        Assert.Equal(1e-320, PyMathFn.Hypot(1e-320, 0));
        Assert.Equal(350.0, PyMathFn.Mod(-10.0, 360.0));
        Assert.Equal(0.0, PyMathFn.Mod(720.0, 360.0));
        Assert.Equal(-1, PdfPage.Quarter(0.3, 0.3));
        Assert.Equal(1, PdfPage.Quarter(0.0, 2.0));
        Assert.Equal(3, PdfPage.Quarter(0.01, -2.0));
    }
}
