using System.Text.Json;

namespace MynaOcr.Tests;

/// <summary>Output/Zlib.cs against CPython's zlib.compress (zlib 1.3), byte for byte (fixtures: tools/reference/dump_zlib.py).</summary>
public sealed class ZlibTests
{
    [Fact]
    public void CompressMatchesPython()
    {
        using JsonDocument j = JsonDocument.Parse(File.ReadAllBytes(TestData.RequireFixture("output/zlib.json")));
        int n = 0;
        foreach (JsonElement c in j.RootElement.EnumerateArray())
        {
            byte[] input = Convert.FromBase64String(c.GetProperty("input").GetString()!);
            byte[] expected = Convert.FromBase64String(c.GetProperty("output").GetString()!);
            byte[] actual = Zlib.Compress(input, c.GetProperty("level").GetInt32());
            Assert.True(expected.AsSpan().SequenceEqual(actual), $"case {n}: {input.Length} bytes, level {c.GetProperty("level")}: {expected.Length} vs {actual.Length} bytes");
            n++;
        }

        Assert.True(n > 50);
    }
}
