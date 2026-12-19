namespace NanoOcr.Tests;

/// <summary>Where the models come from: a model folder, else the NanoOCR.Models package (not referenced here), else a
/// clear error.</summary>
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
