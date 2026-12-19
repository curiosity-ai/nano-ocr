namespace MynaOcr.Tests;

/// <summary>
/// Reading pages concurrently changes nothing: <see cref="MynaOCR.ConvertMany"/> (pages at once, converters sharing their
/// model sessions) gives every page of the corpus — images, the multi-page TIFF, PDFs with text layers, scans and marks —
/// the HTML, JSON and markdown <see cref="MynaOCR.Convert"/> gives it, one document at a time on every core.
/// </summary>
public sealed class ConcurrencyTests
{
    private static List<string> Corpus()
    {
        string dir = TestData.Documents ?? throw Xunit.Sdk.SkipException.ForSkip("tests/data not found");
        return [.. Directory.EnumerateFiles(dir).Where(f => !f.EndsWith(".md", StringComparison.Ordinal)).Order(StringComparer.Ordinal)];
    }

    [Fact]
    public void ConvertManyEqualsConvert()
    {
        string models = TestData.RequireModels();
        List<string> files = Corpus();
        var one = new MynaOCR(new MynaOcrOptions { ModelDir = models, Threads = 4 });
        var expected = files.ToDictionary(f => f, f => one.Convert(f).Select(p => (p.Html, p.Json, p.Markdown)).ToList());
        var many = new MynaOCR(new MynaOcrOptions { ModelDir = models, Threads = 4 });
        for (int round = 0; round < 2; round++)   // the second round reuses the pooled converters
        {
            int seen = 0;
            foreach (var (path, pages, err) in many.ConvertMany(files))
            {
                Assert.Null(err);
                Assert.Equal(files[seen++], path);
                var got = pages!.Select(p => (p.Html, p.Json, p.Markdown)).ToList();
                Assert.Equal(expected[path].Count, got.Count);
                for (int i = 0; i < got.Count; i++) Assert.True(expected[path][i] == got[i], $"{Path.GetFileName(path)} page {i} differs");
            }

            Assert.Equal(files.Count, seen);
        }
    }
}
