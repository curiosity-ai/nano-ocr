using System.Reflection;

namespace MynaOcr;

/// <summary>
/// Finds the model folder a <see cref="Converter"/> reads: <see cref="MynaOcrOptions.ModelDir"/> when set; otherwise the
/// models embedded in the <c>MynaOCR.Models</c> package (assembly <c>MynaOcr.Models</c>), extracted once into a cache
/// folder; otherwise an error that says how to get them.
/// </summary>
/// <remarks>
/// The models package carries no code the library calls: it is an assembly of embedded resources named
/// <c>MynaOcr.Models/&lt;file&gt;</c>, found by name (<see cref="Assembly.Load(AssemblyName)"/>, which a trimmed or
/// native-AOT app keeps because the package roots the assembly in its build targets). The pipeline reads its models by
/// path (ONNX files, lexicon tries, npz tables, JSON), so they are written to disk once, under a folder named after the
/// package's contents, and every later process reuses it.
/// </remarks>
public static class ModelLocator
{
    /// <summary>The assembly that holds the embedded models.</summary>
    public const string ModelsAssembly = "MynaOcr.Models";

    /// <summary>Prefix of the embedded models' resource names.</summary>
    public const string ResourcePrefix = "MynaOcr.Models/";

    private static readonly Lock Gate = new();

    /// <summary>The model folder for <paramref name="options"/>.</summary>
    /// <exception cref="InvalidOperationException">No <see cref="MynaOcrOptions.ModelDir"/> and no models package.</exception>
    /// <exception cref="DirectoryNotFoundException"><see cref="MynaOcrOptions.ModelDir"/> is not a model folder.</exception>
    public static string Resolve(MynaOcrOptions options)
    {
        if (options.ModelDir is { } dir)
        {
            if (!File.Exists(Path.Combine(dir, "det.onnx")))
                throw new DirectoryNotFoundException($"{dir}: not a Myna OCR model folder (no det.onnx); `myna-ocr download --models {dir}` fetches one");
            return dir;
        }

        return Embedded(options.ModelCacheDir) ?? throw new InvalidOperationException(
            "No Myna OCR models: set MynaOcrOptions.ModelDir to the model folder (`myna-ocr download --models DIR` fetches the " +
            "released greasebird/myna-ocr folder from Hugging Face), or reference the MynaOCR.Models package, which embeds them.");
    }

    /// <summary>The embedded models' folder (extracted on first use), or null when the models package is not there.</summary>
    /// <param name="cacheDir">Where to extract (null: <c>%LOCALAPPDATA%/MynaOCR/models</c>, else the temp folder).</param>
    public static string? Embedded(string? cacheDir = null)
    {
        Assembly? asm = ModelsAssemblyOrNull();
        if (asm is null) return null;
        string[] names = [.. asm.GetManifestResourceNames().Where(n => n.StartsWith(ResourcePrefix, StringComparison.Ordinal)).Order(StringComparer.Ordinal)];
        // slanet_plus.onnx is embedded whatever the build had; the model folder is there when det.onnx is
        if (!names.Contains(ResourcePrefix + "det.onnx", StringComparer.Ordinal))
            throw new InvalidOperationException($"{ModelsAssembly} holds no models (it was built without a model folder): set " +
                                                "MynaOcrOptions.ModelDir / --models; `myna-ocr download --models DIR` fetches the released folder");

        // The folder is named after what the package holds: its version and every file's name and length.
        var key = new System.Text.StringBuilder(asm.GetName().Version?.ToString() ?? "0");
        foreach (string n in names)
        {
            using Stream s = asm.GetManifestResourceStream(n)!;
            key.Append('|').Append(n).Append(':').Append(s.Length);
        }

        string hash = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(key.ToString())))[..16];
        string root = cacheDir ?? DefaultCache();
        string target = Path.Combine(root, hash);
        string done = Path.Combine(target, ".complete");
        if (File.Exists(done)) return target;
        lock (Gate)
        {
            if (File.Exists(done)) return target;
            Directory.CreateDirectory(root);
            // Extract to a private folder and move it into place, so a concurrent process never sees half a folder.
            string tmp = Path.Combine(root, $"{hash}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp");
            Directory.CreateDirectory(tmp);
            try
            {
                foreach (string n in names)
                {
                    string rel = n[ResourcePrefix.Length..];
                    string dst = Path.GetFullPath(Path.Combine(tmp, rel));
                    if (!dst.StartsWith(Path.GetFullPath(tmp), StringComparison.Ordinal)) continue;
                    Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
                    using Stream src = asm.GetManifestResourceStream(n)!;
                    using FileStream fs = File.Create(dst);
                    src.CopyTo(fs);
                }

                File.WriteAllText(Path.Combine(tmp, ".complete"), key.ToString());
                try
                {
                    Directory.Move(tmp, target);
                }
                catch (IOException) when (File.Exists(done))
                {
                    // another process got there first
                }
            }
            finally
            {
                if (Directory.Exists(tmp)) Directory.Delete(tmp, recursive: true);
            }
        }

        return File.Exists(done) ? target : throw new IOException($"could not extract the embedded models to {target}");
    }

    /// <summary>One file of the <c>MynaOCR.Models</c> package as a stream (null when the package or the file is not
    /// there); the caller disposes it.</summary>
    public static Stream? EmbeddedStream(string file) =>
        ModelsAssemblyOrNull()?.GetManifestResourceStream(ResourcePrefix + file);

    private static string DefaultCache()
    {
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        return Path.Combine(string.IsNullOrEmpty(local) ? Path.GetTempPath() : local, "MynaOCR", "models");
    }

    private static Assembly? ModelsAssemblyOrNull()
    {
        foreach (Assembly a in AppDomain.CurrentDomain.GetAssemblies())
            if (a.GetName().Name == ModelsAssembly) return a;
        try
        {
            return Assembly.Load(new AssemblyName(ModelsAssembly));
        }
        catch (Exception e) when (e is FileNotFoundException or FileLoadException or BadImageFormatException or PlatformNotSupportedException)
        {
            return null;
        }
    }
}
