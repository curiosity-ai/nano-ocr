namespace NanoOcr.Tests;

/// <summary>Where the models come from: a model folder, else the NanoOCR.Models package (built, but not referenced
/// here), else a clear error.</summary>
public sealed class ModelLocatorTests
{
    [Fact]
    public void AModelFolderIsUsedAsItIs()
    {
        string models = TestData.RequireModels();
        Assert.Equal(models, ModelLocator.Resolve(new NanoOcrOptions { ModelDir = models }));
        Assert.Throws<DirectoryNotFoundException>(() => ModelLocator.Resolve(new NanoOcrOptions { ModelDir = Path.GetTempPath() }));
    }

    [Fact]
    public void WithoutModelsTheErrorSaysHowToGetThem()
    {
        Assert.Null(ModelLocator.Embedded());
        var e = Assert.Throws<InvalidOperationException>(() => ModelLocator.Resolve(new NanoOcrOptions()));
        Assert.Contains("nano-ocr download", e.Message, StringComparison.Ordinal);
        Assert.Contains("NanoOCR.Models", e.Message, StringComparison.Ordinal);
    }
}

/// <summary>The NanoOCR.Models assembly embeds every file of the committed model folder and SLANet, byte for byte, and
/// those files are the released ones (src/NanoOcr.Models/SHA256SUMS). Read with System.Reflection.Metadata, so the
/// assembly is never loaded and <see cref="ModelLocatorTests"/> still sees no models package.</summary>
public sealed class EmbeddedModelsTests
{
    [Fact]
    public void TheCommittedFolderMatchesItsPinnedHashes()
    {
        string project = TestData.ModelsProject ?? throw Xunit.Sdk.SkipException.ForSkip("src/NanoOcr.Models not found");
        string models = Path.Combine(project, "Models");
        var pinned = File.ReadAllLines(Path.Combine(project, "SHA256SUMS")).Where(l => l.Length > 0)
            .Select(l => l.Split("  ", 2)).ToDictionary(p => p[1], p => p[0], StringComparer.Ordinal);
        string[] files = [.. Directory.GetFiles(models).Select(Path.GetFileName).Where(f => !f!.StartsWith('.')).Order(StringComparer.Ordinal)!];
        Assert.Equal(pinned.Keys.Order(StringComparer.Ordinal), files);
        foreach (string f in files)
            Assert.True(pinned[f] == Sha256(File.ReadAllBytes(Path.Combine(models, f))), $"{f}: SHA-256 differs from SHA256SUMS");
        Assert.Contains("det.onnx", files);
        Assert.Equal(50, files.Length);
    }

    [Fact]
    public void ThePackageEmbedsEveryModelFile()
    {
        string project = TestData.ModelsProject ?? throw Xunit.Sdk.SkipException.ForSkip("src/NanoOcr.Models not found");
        string dll = Path.Combine(AppContext.BaseDirectory, "embedded-models", ModelLocator.ModelsAssembly + ".dll");
        Assert.True(File.Exists(dll), $"{dll} not built");
        Dictionary<string, byte[]> embedded = Resources(dll);

        var expected = Directory.GetFiles(Path.Combine(project, "Models")).Where(f => !Path.GetFileName(f).StartsWith('.'))
            .Append(Path.Combine(project, "SlaNet", "slanet_plus.onnx"))
            .ToDictionary(f => ModelLocator.ResourcePrefix + Path.GetFileName(f), StringComparer.Ordinal);
        Assert.Equal(expected.Keys.Order(StringComparer.Ordinal), embedded.Keys.Where(k => k.StartsWith(ModelLocator.ResourcePrefix, StringComparison.Ordinal)).Order(StringComparer.Ordinal));
        foreach (var (name, path) in expected)
            Assert.True(embedded[name].AsSpan().SequenceEqual(File.ReadAllBytes(path)), $"{name}: embedded bytes differ from {path}");
    }

    private static string Sha256(byte[] data) => Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(data));

    private static Dictionary<string, byte[]> Resources(string dll)
    {
        using var pe = new System.Reflection.PortableExecutable.PEReader(File.OpenRead(dll));
        System.Reflection.Metadata.MetadataReader md = System.Reflection.Metadata.PEReaderExtensions.GetMetadataReader(pe);
        var cor = pe.PEHeaders.CorHeader!;
        System.Reflection.PortableExecutable.PEMemoryBlock block = pe.GetSectionData(cor.ResourcesDirectory.RelativeVirtualAddress);
        System.Reflection.Metadata.BlobReader all = block.GetReader(0, cor.ResourcesDirectory.Size);
        var result = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        foreach (System.Reflection.Metadata.ManifestResourceHandle h in md.ManifestResources)
        {
            System.Reflection.Metadata.ManifestResource r = md.GetManifestResource(h);
            if (!r.Implementation.IsNil) continue;   // not in this file
            all.Offset = (int)r.Offset;
            int length = all.ReadInt32();
            result[md.GetString(r.Name)] = all.ReadBytes(length);
        }

        return result;
    }
}
