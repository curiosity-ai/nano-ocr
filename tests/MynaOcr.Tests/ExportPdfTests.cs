using System.Text.Json;
using MynaOcr.Imaging;

namespace MynaOcr.Tests;

/// <summary>
/// export.SearchablePDF and its parts against Python: the JPEG image stream (cv2.imencode) on every corpus page image,
/// and the whole searchable PDF of every corpus document and of synthetic pages, byte for byte (fixtures:
/// tools/reference/dump_output.py, dump_output_synth.py).
/// </summary>
public sealed class ExportPdfTests
{
    /// <summary>A 2-D uint8 .npy array.</summary>
    internal static GrayImage LoadNpy(string path)
    {
        byte[] b = File.ReadAllBytes(path);
        int hlen = BitConverter.ToUInt16(b, 8);
        string header = System.Text.Encoding.ASCII.GetString(b, 10, hlen);
        Assert.Contains("'descr': '|u1'", header);
        Assert.Contains("'fortran_order': False", header);
        string shape = header[(header.IndexOf("'shape': (", StringComparison.Ordinal) + 10)..];
        shape = shape[..shape.IndexOf(')')];
        int[] dims = [.. shape.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse)];
        Assert.Equal(2, dims.Length);
        return new GrayImage(dims[1], dims[0], b[(10 + hlen)..]);
    }

    [Theory]
    [MemberData(nameof(OutputFixtures.DocumentData), MemberType = typeof(OutputFixtures))]
    public void JpegMatchesOpenCv(string doc)
    {
        string dir = TestData.RequireFixture($"output/{doc}");
        int n = 0;
        for (int k = 0; File.Exists(Path.Combine(dir, $"resized_{k}.npy")); k++, n++)
        {
            GrayImage g = LoadNpy(Path.Combine(dir, $"resized_{k}.npy"));
            byte[] expected = File.ReadAllBytes(Path.Combine(dir, $"jpeg_{k}.jpg"));
            byte[] actual = JpegEncoder.Encode(g, 80);
            Assert.True(expected.AsSpan().SequenceEqual(actual), $"page {k}: {expected.Length} vs {actual.Length} bytes, first difference at {expected.AsSpan().CommonPrefixLength(actual)}");
        }

        Assert.True(n > 0);
    }

    [Theory]
    [MemberData(nameof(OutputFixtures.DocumentData), MemberType = typeof(OutputFixtures))]
    public void SearchablePdfMatchesPython(string doc)
    {
        string dir = TestData.RequireFixture($"output/{doc}");
        using JsonDocument j = OutputFixtures.Load(doc, "pages.json");
        var w = new SearchablePdf();
        int k = 0;
        foreach (JsonElement p in j.RootElement.GetProperty("pages").EnumerateArray())
        {
            Page page = OutputFixtures.Page(p.GetProperty("page"));
            w.Add(LoadNpy(Path.Combine(dir, $"gray_{k}.npy")), page);
            k++;
        }

        using var ms = new MemoryStream();
        w.Save(ms);
        byte[] expected = File.ReadAllBytes(Path.Combine(dir, "searchable.pdf"));
        byte[] actual = ms.ToArray();
        Assert.True(expected.AsSpan().SequenceEqual(actual),
            $"{expected.Length} vs {actual.Length} bytes, first difference at {expected.AsSpan().CommonPrefixLength(actual)}");
    }

    [Fact]
    public void SyntheticSearchablePdf()
    {
        using JsonDocument j = JsonDocument.Parse(File.ReadAllBytes(TestData.RequireFixture("output/synth_pdf.json")));
        int n = 0;
        foreach (JsonElement doc in j.RootElement.EnumerateArray())
        {
            var w = new SearchablePdf();
            foreach (JsonElement p in doc.GetProperty("pages").EnumerateArray())
            {
                Page page = OutputFixtures.Page(p.GetProperty("page"));
                var g = new GrayImage(p.GetProperty("gray_w").GetInt32(), p.GetProperty("gray_h").GetInt32(),
                    Convert.FromBase64String(p.GetProperty("gray").GetString()!));
                JsonElement dpi = p.GetProperty("dpi");
                w.Add(g, page, dpi.ValueKind == JsonValueKind.Null ? null : dpi.GetDouble());
            }

            using var ms = new MemoryStream();
            w.Save(ms);
            byte[] expected = Convert.FromBase64String(doc.GetProperty("pdf").GetString()!);
            byte[] actual = ms.ToArray();
            Assert.True(expected.AsSpan().SequenceEqual(actual),
                $"document {n}: {expected.Length} vs {actual.Length} bytes, first difference at {expected.AsSpan().CommonPrefixLength(actual)}");
            n++;
        }

        Assert.Equal(3, n);
    }
}
