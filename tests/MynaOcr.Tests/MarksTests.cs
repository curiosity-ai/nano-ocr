using System.Text.Json;

namespace MynaOcr.Tests;

/// <summary>
/// shrike (Marks/) against Python: the corpus pages detect() reaches (features of the words and rules extract_page read,
/// spans), synthetic strokes over those pages (features to the last bit, probabilities, predictions, spans), and
/// mark_html / mark_markdown on corpus HTML with synthetic spans. Fixtures: dump_output.py, dump_output_synth.py.
/// </summary>
public sealed class MarksTests
{
    private static ShrikeModel Model() => ShrikeDetect.LoadModel(Path.Combine(TestData.RequireModels(), "shrike.json"));

    private static (int, int, int) Rgb(JsonElement c) => (c[0].GetInt32(), c[1].GetInt32(), c[2].GetInt32());

    private static List<ShrikeWord> Words(JsonElement ws) => ws.EnumerateArray().Select(w => new ShrikeWord
    {
        Text = w.GetProperty("text").GetString()!,
        X0 = w.GetProperty("x0").GetDouble(),
        Y0 = w.GetProperty("y0").GetDouble(),
        X1 = w.GetProperty("x1").GetDouble(),
        Y1 = w.GetProperty("y1").GetDouble(),
        Size = w.GetProperty("size").GetDouble(),
        Color = Rgb(w.GetProperty("color")),
        Chars = w.GetProperty("chars").EnumerateArray().Select(c => (c[0].GetDouble(), c[1].GetDouble())).ToList(),
        Line = w.GetProperty("line").GetInt32(),
        Link = w.GetProperty("link").GetBoolean(),
        Invisible = w.TryGetProperty("invisible", out var inv) && inv.GetBoolean(),
        GlueLeft = w.TryGetProperty("glue_left", out var gl) && gl.GetBoolean(),
        GlueRight = w.TryGetProperty("glue_right", out var gr) && gr.GetBoolean(),
        Img = w.TryGetProperty("img", out var img) ? img.GetInt32() : 0,
    }).ToList();

    private static List<ShrikeRule> Rules(JsonElement rs) => rs.EnumerateArray().Select(r => new ShrikeRule
    {
        X0 = r.GetProperty("x0").GetDouble(),
        Y0 = r.GetProperty("y0").GetDouble(),
        X1 = r.GetProperty("x1").GetDouble(),
        Y1 = r.GetProperty("y1").GetDouble(),
        Thick = r.GetProperty("thick").GetDouble(),
        Color = Rgb(r.GetProperty("color")),
        Kind = r.GetProperty("kind").GetString()!,
        Dash = r.TryGetProperty("dash", out var d) ? d.GetInt32() : 0,
    }).ToList();

    private static ShrikeSpan Span(JsonElement s) => new()
    {
        Page = s.TryGetProperty("page", out var p) ? p.GetInt32() : 0,
        Kind = s.GetProperty("kind").GetString()!,
        Text = s.GetProperty("text").GetString()!,
        Bbox = s.TryGetProperty("bbox", out var b) ? [.. b.EnumerateArray().Select(v => v.GetDouble())] : [],
        Source = s.GetProperty("source").GetString()!,
        Left = s.TryGetProperty("left", out var l) ? l.GetString()! : "",
        Right = s.TryGetProperty("right", out var r) ? r.GetString()! : "",
        GlueLeft = s.TryGetProperty("glue_left", out var gl) && gl.GetBoolean(),
        GlueRight = s.TryGetProperty("glue_right", out var gr) && gr.GetBoolean(),
        Words = s.TryGetProperty("words", out var ws)
            ? [.. ws.EnumerateArray().Select(w => new ShrikeSpanWord(w.GetProperty("text").GetString()!, [.. w.GetProperty("bbox").EnumerateArray().Select(v => v.GetDouble())]))]
            : [],
    };

    private static void AssertSpans(JsonElement expected, List<ShrikeSpan> actual)
    {
        var exp = expected.EnumerateArray().Select(Span).ToList();
        Assert.Equal(exp.Count, actual.Count);
        for (int i = 0; i < exp.Count; i++)
        {
            ShrikeSpan e = exp[i], a = actual[i];
            Assert.Equal((e.Page, e.Kind, e.Text, e.Source, e.Left, e.Right, e.GlueLeft, e.GlueRight),
                (a.Page, a.Kind, a.Text, a.Source, a.Left, a.Right, a.GlueLeft, a.GlueRight));
            Assert.Equal(exp[i].Bbox, actual[i].Bbox);
            Assert.Equal(exp[i].Words.Select(w => (w.Text, string.Join(",", w.Bbox))), actual[i].Words.Select(w => (w.Text, string.Join(",", w.Bbox))));
        }
    }

    [Theory]
    [InlineData("arxiv_math")]
    [InlineData("digital")]
    public void CorpusDetect(string doc)
    {
        ShrikeModel model = Model();
        using JsonDocument j = OutputFixtures.Load(doc, "marks.json");
        int n = 0;
        foreach (JsonElement call in j.RootElement.GetProperty("detect").EnumerateArray())
        {
            Assert.Equal("text", call.GetProperty("mode").GetString());
            int index = call.GetProperty("pages")[0].GetInt32();
            ShrikePage? page = null;
            if (call.TryGetProperty("extract", out JsonElement ex))
            {
                page = new ShrikePage
                {
                    Words = Words(ex.GetProperty("words")),
                    Rules = Rules(ex.GetProperty("rules")),
                    Width = ex.GetProperty("wh")[0].GetDouble(),
                    Height = ex.GetProperty("wh")[1].GetDouble(),
                };
                if (call.TryGetProperty("features", out JsonElement feats))
                {
                    double[][] x = ShrikeFeatures.PageFeatures(page.Words, page.Rules, page.Width);
                    AssertFeatures(feats, x);
                }
            }
            else
            {
                Assert.True(call.GetProperty("raw_rules_empty").GetBoolean());
            }

            AssertSpans(call.GetProperty("spans"), ShrikeDetect.DetectText(index, page, model));
            n++;
        }

        Assert.True(n > 0);
    }

    private static void AssertFeatures(JsonElement expected, double[][] actual)
    {
        Assert.Equal(expected.GetArrayLength(), actual.Length);
        int i = 0;
        foreach (JsonElement row in expected.EnumerateArray())
        {
            double[] e = [.. row.EnumerateArray().Select(v => v.GetDouble())];
            Assert.Equal(e.Length, actual[i].Length);
            for (int k = 0; k < e.Length; k++)
                Assert.True(BitConverter.DoubleToInt64Bits(e[k]) == BitConverter.DoubleToInt64Bits(actual[i][k]) || e[k] == actual[i][k],
                    $"word {i} feature {ShrikeFeatures.Names[k]}: {e[k]:R} vs {actual[i][k]:R}");
            i++;
        }
    }

    [Fact]
    public void SyntheticStrokes()
    {
        ShrikeModel model = Model();
        using JsonDocument j = JsonDocument.Parse(File.ReadAllBytes(TestData.RequireFixture("output/synth_shrike.json")));
        int spans = 0;
        foreach (JsonElement c in j.RootElement.EnumerateArray())
        {
            var words = Words(c.GetProperty("words"));
            var rules = Rules(c.GetProperty("rules"));
            double w = c.GetProperty("wh")[0].GetDouble();
            double[][] x = ShrikeFeatures.PageFeatures(words, rules, w);
            AssertFeatures(c.GetProperty("features"), x);
            int i = 0;
            foreach (JsonElement p in c.GetProperty("probs").EnumerateArray())
            {
                Assert.Equal(p[0].GetDouble(), model.Strike.Prob(x[i]));
                Assert.Equal(p[1].GetDouble(), model.Under.Prob(x[i]));
                i++;
            }

            var preds = model.Predict(x);
            Assert.Equal(c.GetProperty("preds").EnumerateArray().Select(p => (p[0].GetBoolean(), p[1].GetBoolean())), preds);
            JsonElement sp = c.GetProperty("spans");
            int index = sp.GetArrayLength() > 0 ? sp[0].GetProperty("page").GetInt32() : 0;
            AssertSpans(sp, ShrikeDetect.PageSpans(index, words, rules, w, model));
            spans += sp.GetArrayLength();
        }

        Assert.True(spans > 100);
    }

    [Fact]
    public void MarkMarkdownAndHtml()
    {
        using JsonDocument j = JsonDocument.Parse(File.ReadAllBytes(TestData.RequireFixture("output/synth_mark.json")));
        int n = 0;
        foreach (JsonElement c in j.RootElement.EnumerateArray())
        {
            var spans = c.GetProperty("spans").EnumerateArray().Select(Span).ToList();
            string md = c.GetProperty("md").GetString()!;
            bool html = c.GetProperty("html").GetBoolean(), replace = c.GetProperty("replace").GetBoolean();
            string got = html ? ShrikeApply.MarkHtml(md, spans, replace) : ShrikeApply.MarkMarkdown(md, spans, html, replace);
            Assert.True(c.GetProperty("out").GetString() == got, $"case {n}:\nexpected {c.GetProperty("out").GetString()}\nactual   {got}");
            n++;
        }
    }

    [Theory]
    [InlineData("abcdef", "abcxef")]
    [InlineData("", "")]
    [InlineData("aaaa", "aa")]
    [InlineData("the quick brown", "teh quikc brwon")]
    public void SequenceMatcherRatio(string a, string b)
    {
        // difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), computed in CPython 3.13
        double expected = (a, b) switch
        {
            ("abcdef", "abcxef") => 0.8333333333333334,
            ("", "") => 1.0,
            ("aaaa", "aa") => 0.6666666666666666,
            _ => 0.8,
        };
        Assert.Equal(expected, ShrikeApply.SequenceMatcherRatio([.. a.Select(ch => (int)ch)], [.. b.Select(ch => (int)ch)]));
    }
}
