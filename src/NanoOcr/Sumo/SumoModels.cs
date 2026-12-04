using System.Security.Cryptography;
using System.Text.Json;

namespace NanoOcr.Sumo;

/// <summary>
/// The SumoOCR tiny model set (<c>docsumo/sumoOCR-tiny</c> on Hugging Face): the INT8 QDQ text
/// detector <c>det.onnx</c>, the recognizer <c>rec.onnx</c>, its 758 classes and the input height.
/// The files are not embedded: <see cref="HuggingFaceDownloader"/> fetches them once into a cache
/// folder, at a pinned revision, and checks every file's SHA-256 before it is used.
/// </summary>
public sealed class SumoModels
{
    /// <summary>The Hugging Face repository.</summary>
    public const string Repository = "docsumo/sumoOCR-tiny";

    /// <summary>The revision the port was validated against (sumoocr 1.0.0).</summary>
    public const string Revision = "09471fb1612668491f9904a14e0407e76d7aaae8";

    /// <summary>Files of the set (paths in the repository) and their SHA-256.</summary>
    public static readonly IReadOnlyList<(string Path, string Sha256)> Files =
    [
        ("sumoocr/models/det.onnx", "78bed24595282cb897e1cd51e09fb620b85a0f8a7551d81cd640c49e933bf86e"),
        ("sumoocr/models/rec.onnx", "8db35a6113fab67651cda4f146899ca8fc4a0475d95f324b03964ec6519d2d2d"),
        ("sumoocr/models/rec.classes.json", "f0535c555ba12fea4620ebcaf6fa44d84f7870322db28645d59bfd5292c8aeaa"),
        ("sumoocr/models/config.json", "13bd7314454407e72f927a9d1fbe2cea20b1d2b92087bba9e6419df6b7aeceec"),
    ];

    private SumoModels(string folder, byte[] det, byte[] rec, string[] classes, int height)
    {
        Folder = folder;
        Detector = det;
        Recognizer = rec;
        Classes = classes;
        Height = height;
    }

    /// <summary>The folder the files were read from.</summary>
    public string Folder { get; }

    /// <summary>The detector's ONNX bytes.</summary>
    public byte[] Detector { get; }

    /// <summary>The recognizer's ONNX bytes.</summary>
    public byte[] Recognizer { get; }

    /// <summary>The recognizer's classes: 0 is the CTC blank, the last one the space.</summary>
    public string[] Classes { get; }

    /// <summary>The recognizer's input height (<c>config.json</c>'s <c>H</c>, 40).</summary>
    public int Height { get; }

    /// <summary>
    /// Reads the set from <paramref name="folder"/>: a folder holding <c>det.onnx</c>,
    /// <c>rec.onnx</c>, <c>rec.classes.json</c> and <c>config.json</c> (the package's
    /// <c>sumoocr/models</c>, or a download).
    /// </summary>
    public static SumoModels FromFolder(string folder)
    {
        string Path_(string f) => Path.Combine(folder, f);
        foreach (string f in (ReadOnlySpan<string>)["det.onnx", "rec.onnx", "rec.classes.json", "config.json"])
        {
            if (!File.Exists(Path_(f)))
            {
                throw new Models.ModelException($"The SumoOCR model folder {folder} lacks {f}.");
            }
        }

        string[] classes = JsonSerializer.Deserialize(File.ReadAllText(Path_("rec.classes.json")), SumoJson.Default.StringArray)
            ?? throw new Models.ModelException("rec.classes.json is not a list of strings.");
        using JsonDocument cfg = JsonDocument.Parse(File.ReadAllText(Path_("config.json")));
        int height = cfg.RootElement.GetProperty("H").GetInt32();
        return new SumoModels(folder, File.ReadAllBytes(Path_("det.onnx")), File.ReadAllBytes(Path_("rec.onnx")), classes, height);
    }

    /// <summary>
    /// The set from the cache (<see cref="HuggingFaceDownloader.DefaultCacheFolder"/> unless
    /// <paramref name="cacheFolder"/> is given), downloading what is missing.
    /// </summary>
    public static SumoModels Load(string? cacheFolder = null, HttpClient? http = null) =>
        LoadAsync(cacheFolder, http).GetAwaiter().GetResult();

    /// <inheritdoc cref="Load"/>
    public static async Task<SumoModels> LoadAsync(string? cacheFolder = null, HttpClient? http = null, CancellationToken cancel = default)
    {
        var downloader = new HuggingFaceDownloader(Repository, Revision, cacheFolder, http);
        string folder = await downloader.EnsureAsync(Files.Select(f => (f.Path, (string?)f.Sha256)), cancel).ConfigureAwait(false);
        return FromFolder(Path.Combine(folder, "sumoocr", "models"));
    }
}

/// <summary>
/// Downloads files of a Hugging Face model repository at a fixed revision into
/// <c>&lt;cache&gt;/&lt;owner&gt;--&lt;name&gt;/&lt;revision&gt;/&lt;path&gt;</c>, through
/// <c>https://huggingface.co/&lt;repo&gt;/resolve/&lt;revision&gt;/&lt;path&gt;</c>. A file already in
/// the cache with the expected SHA-256 is not fetched again; a download is written to a temporary
/// file, checked, then moved into place, so the cache never holds a partial or wrong file.
/// </summary>
public sealed class HuggingFaceDownloader
{
    private readonly HttpClient _http;

    /// <summary>A downloader for <paramref name="repository"/> (<c>owner/name</c>) at <paramref name="revision"/>.</summary>
    public HuggingFaceDownloader(string repository, string revision, string? cacheFolder = null, HttpClient? http = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(repository);
        ArgumentException.ThrowIfNullOrWhiteSpace(revision);
        Repository = repository;
        Revision = revision;
        CacheFolder = cacheFolder ?? DefaultCacheFolder;
        _http = http ?? SharedClient.Value;
    }

    private static readonly Lazy<HttpClient> SharedClient = new(() =>
        new HttpClient { Timeout = TimeSpan.FromMinutes(5), DefaultRequestHeaders = { { "User-Agent", "NanoOCR" } } });

    /// <summary><c>~/.cache/nano-ocr</c> (the local application-data folder where there is no home).</summary>
    public static string DefaultCacheFolder
    {
        get
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            return string.IsNullOrEmpty(home)
                ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "nano-ocr")
                : Path.Combine(home, ".cache", "nano-ocr");
        }
    }

    /// <summary>The repository, <c>owner/name</c>.</summary>
    public string Repository { get; }

    /// <summary>The revision (a commit hash, branch or tag).</summary>
    public string Revision { get; }

    /// <summary>Root of the cache.</summary>
    public string CacheFolder { get; }

    /// <summary>Where this repository's revision is cached.</summary>
    public string Folder => Path.Combine(CacheFolder, Repository.Replace("/", "--", StringComparison.Ordinal), Revision);

    /// <summary>The download address of <paramref name="path"/>.</summary>
    public Uri Url(string path) => new($"https://huggingface.co/{Repository}/resolve/{Revision}/{path}");

    /// <summary>
    /// Makes sure every file is in the cache with its SHA-256 (a <see langword="null"/> hash
    /// accepts any content) and returns <see cref="Folder"/>.
    /// </summary>
    public async Task<string> EnsureAsync(IEnumerable<(string Path, string? Sha256)> files, CancellationToken cancel = default)
    {
        foreach ((string path, string? sha) in files)
        {
            await EnsureFileAsync(path, sha, cancel).ConfigureAwait(false);
        }

        return Folder;
    }

    /// <summary>Makes sure one file is cached and returns its local path.</summary>
    public async Task<string> EnsureFileAsync(string path, string? sha256, CancellationToken cancel = default)
    {
        string local = Path.Combine(Folder, path.Replace('/', Path.DirectorySeparatorChar));
        if (File.Exists(local) && (sha256 is null || Matches(local, sha256)))
        {
            return local;
        }

        Directory.CreateDirectory(Path.GetDirectoryName(local)!);
        string temp = local + "." + Guid.NewGuid().ToString("N")[..8] + ".part";
        try
        {
            using (HttpResponseMessage response = await _http.GetAsync(Url(path), HttpCompletionOption.ResponseHeadersRead, cancel).ConfigureAwait(false))
            {
                if (!response.IsSuccessStatusCode)
                {
                    throw new Models.ModelException(
                        $"Downloading {Url(path)} failed: HTTP {(int)response.StatusCode} {response.ReasonPhrase}.");
                }

                await using Stream body = await response.Content.ReadAsStreamAsync(cancel).ConfigureAwait(false);
                await using FileStream file = File.Create(temp);
                await body.CopyToAsync(file, cancel).ConfigureAwait(false);
            }

            if (sha256 is not null && !Matches(temp, sha256))
            {
                throw new Models.ModelException($"{Url(path)} does not have the expected SHA-256 {sha256}.");
            }

            File.Move(temp, local, overwrite: true);
            return local;
        }
        finally
        {
            if (File.Exists(temp))
            {
                File.Delete(temp);
            }
        }
    }

    private static bool Matches(string file, string sha256)
    {
        using FileStream s = File.OpenRead(file);
        return Convert.ToHexStringLower(SHA256.HashData(s)) == sha256.ToLowerInvariant();
    }
}

[System.Text.Json.Serialization.JsonSerializable(typeof(string[]))]
internal sealed partial class SumoJson : System.Text.Json.Serialization.JsonSerializerContext;
