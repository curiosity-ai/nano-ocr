namespace MynaOcr.Tests;

/// <summary>Where the models come from: a model folder, else the MynaOCR.Models package (not referenced here), else a
/// clear error.</summary>
public sealed class ModelLocatorTests
{
    [Fact]
    public void AModelFolderIsUsedAsItIs()
    {
        string models = TestData.RequireModels();
        Assert.Equal(models, ModelLocator.Resolve(new MynaOcrOptions { ModelDir = models }));
        Assert.Throws<DirectoryNotFoundException>(() => ModelLocator.Resolve(new MynaOcrOptions { ModelDir = Path.GetTempPath() }));
    }

    [Fact]
    public void WithoutModelsTheErrorSaysHowToGetThem()
    {
        Assert.Null(ModelLocator.Embedded());
        var e = Assert.Throws<InvalidOperationException>(() => ModelLocator.Resolve(new MynaOcrOptions()));
        Assert.Contains("myna-ocr download", e.Message, StringComparison.Ordinal);
        Assert.Contains("MynaOCR.Models", e.Message, StringComparison.Ordinal);
    }
}
