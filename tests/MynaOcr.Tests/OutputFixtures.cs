using System.Text.Json;

namespace MynaOcr.Tests;

/// <summary>
/// Reads tests/fixtures/output (tools/reference/dump_output.py): Python Pages rebuilt as C# <see cref="Page"/>s, and the
/// lexicon word set render.VOCAB.
/// </summary>
internal static class OutputFixtures
{
    public static readonly string[] Documents =
    [
        "arxiv_math", "digital", "multipage_g4", "page_chinese", "page_math", "page_rotated", "page_skewed", "page_two_column",
        "scanned", "synth_arabic", "synth_cyrillic_greek", "synth_formula", "synth_hindi", "synth_korean", "synth_table",
    ];

    public static TheoryData<string> DocumentData()
    {
        var d = new TheoryData<string>();
        foreach (string s in Documents) d.Add(s);
        return d;
    }

    private static readonly Lock VocabLock = new();
    private static bool vocabLoaded;

    /// <summary>Sets <see cref="Render.Vocab"/> to Python's render.VOCAB (as the converter does).</summary>
    public static void LoadVocab()
    {
        lock (VocabLock)
        {
            if (vocabLoaded) return;
            string path = TestData.RequireFixture("output/vocab.json");
            var words = JsonSerializer.Deserialize<List<string>>(File.ReadAllText(path))!;
            Render.Vocab = new HashSet<string>(words, StringComparer.Ordinal);
            vocabLoaded = true;
        }
    }

    public static JsonDocument Load(string doc, string file) =>
        JsonDocument.Parse(File.ReadAllBytes(TestData.RequireFixture($"output/{doc}/{file}")), new JsonDocumentOptions { MaxDepth = 256 });

    public static float[] Box(JsonElement b)
    {
        Assert.Equal("float32", b.GetProperty("dtype").GetString());
        return b.GetProperty("v").EnumerateArray().Select(x => (float)x.GetDouble()).ToArray();
    }

    private static List<Word> Words(JsonElement ws) =>
        ws.EnumerateArray().Select(w => new Word(Box(w[0]), w[1].GetString()!)).ToList();

    public static Page Page(JsonElement p)
    {
        var segs = new List<Seg>();
        foreach (JsonElement s in p.GetProperty("segs").EnumerateArray())
        {
            JsonElement alt = s.GetProperty("alt"), wsp = s.GetProperty("wspaced");
            segs.Add(new Seg
            {
                Text = s.GetProperty("text").GetString()!,
                Box = Box(s.GetProperty("box")),
                Size = (float)s.GetProperty("size").GetDouble(),
                Bold = (float)s.GetProperty("bold").GetDouble(),
                Quarter = s.GetProperty("quarter").GetInt32(),
                Words = Words(s.GetProperty("words")),
                Source = s.GetProperty("source").GetString()!,
                Conf = (float)s.GetProperty("conf").GetDouble(),
                Line = s.GetProperty("line").GetInt32(),
                Chars = s.GetProperty("chars").EnumerateArray().Select(w => w.EnumerateArray().Select(c => c.GetInt32()).ToList()).ToList(),
                WLoose = s.GetProperty("wloose").EnumerateArray().Select(Box).ToList(),
                WSpaced = wsp.ValueKind == JsonValueKind.Null ? null : Words(wsp),
                Hw = s.GetProperty("hw").GetBoolean(),
                Alt = alt.ValueKind == JsonValueKind.Null ? null : (alt[0].GetString()!, Words(alt[1])),
                AltConf = (float)s.GetProperty("alt_conf").GetDouble(),
                Wg = s.GetProperty("wg").GetString(),
            });
        }

        var blocks = p.GetProperty("blocks").EnumerateArray().Select(b => new Block(
            b.GetProperty("label").GetString()!,
            b.GetProperty("segs").EnumerateArray().Select(i => i.GetInt32()).ToList(),
            Box(b.GetProperty("box")),
            b.GetProperty("html").GetString())).ToList();
        return new Page
        {
            Width = p.GetProperty("width").GetInt32(),
            Height = p.GetProperty("height").GetInt32(),
            Segs = segs,
            Blocks = blocks,
            Source = p.GetProperty("source").GetString()!,
            Rotation = p.GetProperty("rotation").GetInt32(),
            Html = p.GetProperty("html").GetString()!,
            Dpi = p.GetProperty("dpi").GetDouble(),
        };
    }
}
