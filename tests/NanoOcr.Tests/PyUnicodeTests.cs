using System.Text;
using System.Text.Json;
using NanoOcr.Core;

namespace NanoOcr.Tests;

/// <summary>PyUnicode, the shared helpers and their Python originals, on 3000 random strings over many scripts.</summary>
public class PyUnicodeTests
{
    [Fact]
    public void StringPredicatesAndSharedHelpersMatchPython()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(TestData.RequireFixture("unicode/probe.json")));
        Render.Vocab = new HashSet<string> { "cooperation", "co", "operation", "well", "known" };
        bool cg = Lexicon.CyrillicGreek;
        Lexicon.CyrillicGreek = false;   // the probe ran without a converter (a loaded L lexicon sets it, process-wide)
        try
        {
            int n = 0;
            foreach (JsonElement c in doc.RootElement.EnumerateArray())
            {
                if (c.TryGetProperty("pair", out JsonElement pair))
                {
                    Assert.Equal(c.GetProperty("hj").GetString(), Render.HyphenJoin(pair[0].GetString()!, pair[1].GetString()!));
                    continue;
                }

                string s = c.GetProperty("s").GetString()!;
                string ctx = $"case {n++}: {Escape(s)}";
                Assert.True(c.GetProperty("isalpha").GetBoolean() == PyUnicode.IsAlpha(s), ctx + " isalpha");
                Assert.True(c.GetProperty("isdigit").GetBoolean() == PyUnicode.IsDigit(s), ctx + " isdigit");
                Assert.True(c.GetProperty("isupper").GetBoolean() == PyUnicode.IsUpper(s), ctx + " isupper");
                Assert.True(c.GetProperty("islower").GetBoolean() == PyUnicode.IsLower(s), ctx + " islower");
                Assert.True(c.GetProperty("isalnum").GetBoolean() == PyUnicode.IsAlnum(s), ctx + " isalnum");
                Assert.True(c.GetProperty("isspace").GetBoolean() == PyUnicode.IsSpace(s), ctx + " isspace");
                Assert.Equal(c.GetProperty("strip").GetString(), PyUnicode.Strip(s));
                Assert.Equal(c.GetProperty("split").EnumerateArray().Select(e => e.GetString()!), PyUnicode.Split(s));
                Assert.Equal(c.GetProperty("rtl").GetDouble(), TextLines.RtlShare(s));
                Assert.Equal(c.GetProperty("words").EnumerateArray().Select(e => e.GetString()!), Lexicon.Words(s));
                var runes = s.EnumerateRunes().Select(r => r.Value).ToArray();
                Assert.Equal(c.GetProperty("cat").EnumerateArray().Select(e => e.GetString()!), runes.Select(PyUnicode.Category));
                Assert.Equal(c.GetProperty("bidi").EnumerateArray().Select(e => e.GetString()!), runes.Select(PyUnicode.Bidirectional));
                JsonElement first = c.GetProperty("first");
                Assert.Equal(first.ValueKind == JsonValueKind.Null ? null : first.GetString(), Render.MatchFirst(s));
                string?[] hj = [.. new[] { "operation", "Well", "known", "x", "9" }.Select(t => Render.HyphenJoin(s, t))];
                Assert.Equal(c.GetProperty("hj").EnumerateArray().Select(e => e.ValueKind == JsonValueKind.Null ? null : e.GetString()), hj);
            }
        }
        finally
        {
            Render.Vocab = null;
            Lexicon.CyrillicGreek = cg;
        }
    }

    [Fact]
    public void NormalizeMatchesUnicodedata()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(TestData.RequireFixture("unicode/norm.json")));
        foreach (JsonElement c in doc.RootElement.EnumerateArray())
        {
            string s = c.GetProperty("s").GetString()!;
            foreach (string f in (string[])["NFC", "NFD", "NFKC", "NFKD"])
                Assert.True(c.GetProperty(f).GetString() == PyNormalize.Normalize(f, s), $"{f} of {Escape(s)}: {Escape(PyNormalize.Normalize(f, s))} vs {Escape(c.GetProperty(f).GetString()!)}");
        }
    }

    private static string Escape(string s) => string.Concat(s.EnumerateRunes().Select(r => r.Value < 128 ? r.ToString() : $"\\u{r.Value:X4}"));
}
