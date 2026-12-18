using System.Text.Json;
using MynaOcr.Onnx;

namespace MynaOcr.Tests;

/// <summary>
/// The layout area against Python, on every corpus document (fixtures: tools/reference/dump_layout.py, model runs:
/// tools/reference/trace_models.py). Structure.blocks / table_html, order_blocks (with OrderNet), TableReader and
/// blocks_simple run on the recorded inputs with onnxruntime's recorded outputs replayed: every feed must equal Python's
/// (ReplayModels: integers exactly, floats within 1e-4), and blocks (labels, segment indices, float32 boxes, HTML),
/// each segment's WordGraph label, table HTML and the order must equal Python's exactly. Each BlockRules helper is run
/// on every recorded call and must give Python's result exactly (blocks' labels, segments, boxes, HTML and locks).
/// </summary>
public class LayoutTests
{
    public static TheoryData<string> Documents()
    {
        string? dir = TestData.Fixtures is { } f ? Path.Combine(f, "layout") : null;
        return dir is not null && Directory.Exists(dir)
            ? new(Directory.GetFiles(dir, "*.json").Select(Path.GetFileNameWithoutExtension).Order()!)
            : new(["synth_table"]);
    }

    private sealed class Fixture
    {
        public required Dictionary<string, JsonElement> Segs;
        public required List<JsonElement> Calls;

        public static Fixture Load(string doc)
        {
            string p = TestData.RequireFixture(Path.Combine("layout", doc + ".json"));
            using var d = JsonDocument.Parse(File.ReadAllText(p));
            JsonElement root = d.RootElement.Clone();
            return new Fixture
            {
                Segs = root.GetProperty("segs").EnumerateObject().ToDictionary(o => o.Name, o => o.Value),
                Calls = [.. root.GetProperty("calls").EnumerateArray()],
            };
        }

        public List<Seg> SegsOf(JsonElement call) => [.. Segs[call.GetProperty("segs").GetString()!].EnumerateArray().Select(ToSeg)];
    }

    // ------------------------------------------------------------------ JSON -> port types

    private static float[] F32(JsonElement e) => [.. e.EnumerateArray().Select(v => (float)v.GetDouble())];

    private static List<Word> Words(JsonElement e) => [.. e.EnumerateArray().Select(w => new Word(F32(w[0]), w[1].GetString()!))];

    internal static Seg ToSeg(JsonElement s) => new()
    {
        Text = s.GetProperty("text").GetString()!,
        Box = F32(s.GetProperty("box")),
        Size = (float)s.GetProperty("size").GetDouble(),
        Bold = (float)s.GetProperty("bold").GetDouble(),
        Quarter = s.GetProperty("quarter").GetInt32(),
        Words = Words(s.GetProperty("words")),
        Source = s.GetProperty("source").GetString()!,
        Conf = (float)s.GetProperty("conf").GetDouble(),
        Line = s.GetProperty("line").GetInt32(),
        Chars = [.. s.GetProperty("chars").EnumerateArray().Select(w => w.EnumerateArray().Select(c => c.GetInt32()).ToList())],
        WLoose = [.. s.GetProperty("wloose").EnumerateArray().Select(F32)],
        WSpaced = s.GetProperty("wspaced").ValueKind == JsonValueKind.Null ? null : Words(s.GetProperty("wspaced")),
        Hw = s.GetProperty("hw").GetBoolean(),
        Alt = s.GetProperty("alt").ValueKind == JsonValueKind.Null ? null : (s.GetProperty("alt")[0].GetString()!, Words(s.GetProperty("alt")[1])),
        AltConf = (float)s.GetProperty("alt_conf").GetDouble(),
        Wg = s.GetProperty("wg").ValueKind == JsonValueKind.Null ? null : s.GetProperty("wg").GetString(),
    };

    private static Block ToBlock(JsonElement b)
    {
        var bl = new Block(b.GetProperty("label").GetString()!, [.. b.GetProperty("segs").EnumerateArray().Select(v => v.GetInt32())],
            F32(b.GetProperty("box")), b.GetProperty("html").ValueKind == JsonValueKind.Null ? null : b.GetProperty("html").GetString());
        if (b.GetProperty("lock").GetBoolean()) BlockRules.Lock(bl);
        return bl;
    }

    private static List<Block> Blocks(JsonElement e) => [.. e.EnumerateArray().Select(ToBlock)];

    private static float[][] Rules(JsonElement e) => [.. e.EnumerateArray().Select(F32)];

    private static string Show(Block b) =>
        $"{b.Label} [{string.Join(",", b.Segs)}] ({string.Join(",", b.Box.Select(v => v.ToString("R")))}) lock={BlockRules.IsLocked(b)} html={b.Html}";

    private static string Show(JsonElement b) =>
        $"{b.GetProperty("label").GetString()} [{string.Join(",", b.GetProperty("segs").EnumerateArray().Select(v => v.GetInt32()))}] " +
        $"({string.Join(",", F32(b.GetProperty("box")).Select(v => v.ToString("R")))}) lock={b.GetProperty("lock").GetBoolean()} " +
        $"html={(b.GetProperty("html").ValueKind == JsonValueKind.Null ? null : b.GetProperty("html").GetString())}";

    private static void SameBlocks(string tag, JsonElement want, IReadOnlyList<Block> got, List<string> diffs, bool locks = true)
    {
        List<string> w = [.. want.EnumerateArray().Select(Show)], g = [.. got.Select(Show)];
        if (!locks)
        {
            w = [.. w.Select(s => System.Text.RegularExpressions.Regex.Replace(s, " lock=\\w+", ""))];
            g = [.. g.Select(s => System.Text.RegularExpressions.Regex.Replace(s, " lock=\\w+", ""))];
        }

        if (w.SequenceEqual(g)) return;
        int i = 0;
        while (i < Math.Min(w.Count, g.Count) && w[i] == g[i]) i++;
        diffs.Add($"{tag}: {g.Count} blocks vs Python {w.Count}; first difference at {i}:\n  C#: {(i < g.Count ? g[i] : "-")}\n  Py: {(i < w.Count ? w[i] : "-")}");
    }

    // ------------------------------------------------------------------ Structure, TableReader, order

    [Theory]
    [MemberData(nameof(Documents))]
    public void StructureTablesAndOrderMatchPython(string doc)
    {
        Fixture fx = Fixture.Load(doc);
        var replay = new ReplayModels(doc);
        string dir = replay.ModelDir;
        var tables = new TableReader(replay, Path.Combine(dir, "tab.onnx"));
        var structures = new Dictionary<string, Structure>();
        Structure St(string model) =>
            structures.TryGetValue(model, out Structure? s) ? s : structures[model] = new Structure(replay, Path.Combine(dir, model), tables);
        OrderNet order = new(replay, Path.Combine(dir, "order.onnx"));
        Dictionary<string, Tensor>? tabRuns = null;
        var diffs = new List<string>();
        int nBlocks = 0, nTables = 0, nOrder = 0, nReader = 0;
        foreach (JsonElement c in fx.Calls)
        {
            string fn = c.GetProperty("fn").GetString()!;
            if (fn == "Structure.blocks")
            {
                List<Seg> segs = fx.SegsOf(c);
                JsonElement r = c.GetProperty("rules");
                (float[][], float[][])? rules = r.ValueKind == JsonValueKind.Null ? null : (Rules(r[0]), Rules(r[1]));
                List<Block> got = St(c.GetProperty("model").GetString()!).Blocks(segs, c.GetProperty("W").GetInt32(), c.GetProperty("H").GetInt32(), rules);
                SameBlocks($"blocks#{nBlocks}", c.GetProperty("out"), got, diffs);
                string?[] wg = [.. c.GetProperty("wg").EnumerateArray().Select(v => v.ValueKind == JsonValueKind.Null ? null : v.GetString())];
                for (int i = 0; i < segs.Count; i++)
                    if (segs[i].Wg != wg[i]) diffs.Add($"blocks#{nBlocks}: seg {i} wg {segs[i].Wg} vs Python {wg[i]}");
                List<Seg> segs2 = fx.SegsOf(c);
                SameBlocks($"blocks_simple#{nBlocks}", c.GetProperty("simple"),
                    Layout.BlocksSimple(segs2, c.GetProperty("W").GetInt32(), c.GetProperty("H").GetInt32()), diffs);
                nBlocks++;
            }
            else if (fn == "Structure.table_html")
            {
                List<Seg> segs = fx.SegsOf(c);
                string? got = St("wordgraph.onnx").TableHtml(segs);
                string? want = c.GetProperty("out").ValueKind == JsonValueKind.Null ? null : c.GetProperty("out").GetString();
                if (got != want) diffs.Add($"table_html#{nTables}:\n  C#: {got}\n  Py: {want}");
                if (c.GetProperty("tables").ValueKind != JsonValueKind.Undefined && c.GetProperty("tab_runs").GetArrayLength() > 0)
                {
                    tabRuns ??= Npz.Load(TestData.RequireFixture(Path.Combine("layout", doc + "_tab.npz")));
                    var served = new Queue<int>(c.GetProperty("tab_runs").EnumerateArray().Select(v => v.GetInt32()));
                    var reader = new TableReader(new Served(tabRuns, served), "tab.onnx");
                    string? g2 = reader.Read(segs);
                    string? w2 = c.GetProperty("tables").ValueKind == JsonValueKind.Null ? null : c.GetProperty("tables").GetString();
                    if (g2 != w2) diffs.Add($"TableReader#{nTables}:\n  C#: {g2}\n  Py: {w2}");
                    nReader++;
                }

                nTables++;
            }
            else if (fn == "order_blocks")
            {
                List<Seg> segs = fx.SegsOf(c);
                List<Block> blocks = Blocks(c.GetProperty("blocks"));
                JsonElement ob = c.GetProperty("obstacles");
                List<float[]>? obstacles = ob.ValueKind == JsonValueKind.Null ? null : [.. ob.EnumerateArray().Select(F32)];
                List<Block> got = Layout.OrderBlocks(blocks, segs, c.GetProperty("W").GetDouble(), c.GetProperty("H").GetDouble(),
                    c.GetProperty("net").GetBoolean() ? order : null, obstacles);
                List<int> gi = [.. got.Select(b => blocks.IndexOf(b))];
                List<int> wi = [.. c.GetProperty("out").EnumerateArray().Select(v => v.GetInt32())];
                if (!gi.SequenceEqual(wi)) diffs.Add($"order#{nOrder}: [{string.Join(",", gi)}] vs Python [{string.Join(",", wi)}]");
                nOrder++;
            }
        }

        Assert.True(diffs.Count == 0, $"{doc}: {diffs.Count} differences\n" + string.Join("\n", diffs.Take(20)));
        Assert.True(replay.Mismatches.Count == 0, "feeds differ from Python's:\n" + string.Join("\n", replay.Mismatches.Take(40)));
        AssertConsumed(replay, doc);

        Console.WriteLine($"{doc}: {nBlocks} blocks, {nTables} table_html, {nReader} TableReader, {nOrder} order_blocks; " +
            $"worst feed error {string.Join(", ", replay.MaxFeedError.Select(kv => $"{kv.Key} {kv.Value:G3}"))}");
    }

    /// <summary>Fails when a recorded run of the layout area's models was not asked for (a replayed session throws "was
    /// not recorded" once its runs are used up).</summary>
    internal static void AssertConsumed(ReplayModels replay, string doc)
    {
        foreach (string model in (string[])["wordgraph_mt.onnx", "wordgraph_tab.onnx", "tab.onnx", "order.onnx"])
        {
            string path = Path.Combine(replay.ModelDir, model);
            if (!replay.Exists(path)) continue;
            IModelSession s = replay.Open(path);
            try
            {
                s.Run(null, new Dictionary<string, Tensor>());
                Assert.Fail($"{doc}: {model} has recorded runs the port did not make");
            }
            catch (InvalidOperationException e) when (e.Message.Contains("was not recorded", StringComparison.Ordinal))
            {
                // every recorded run was consumed
            }
        }
    }

    /// <summary>Serves tab.onnx's outputs recorded by dump_layout.py for TableReader.__call__ (not part of the trace).</summary>
    private sealed class Served(Dictionary<string, Tensor> runs, Queue<int> order) : ModelProvider
    {
        public override bool Exists(string path) => true;

        protected override IModelSession OpenFile(string path) => new Session(runs, order);

        private sealed class Session(Dictionary<string, Tensor> runs, Queue<int> order) : IModelSession
        {
            public string Name => "tab.onnx";
            public IReadOnlyList<string> InputNames => ["feats", "ids", "pairf", "mask"];
            public IReadOnlyList<string> OutputNames => ["pair", "node"];

            public Tensor[] Run(IReadOnlyList<string>? outputs, IReadOnlyDictionary<string, Tensor> feeds)
            {
                int k = order.Dequeue();
                return [runs[$"{k}.pair"], runs[$"{k}.node"]];
            }
        }
    }

    // ------------------------------------------------------------------ BlockRules

    [Theory]
    [MemberData(nameof(Documents))]
    public void BlockRulesMatchPython(string doc)
    {
        Fixture fx = Fixture.Load(doc);
        var diffs = new List<string>();
        var counts = new Dictionary<string, int>();
        foreach (JsonElement c in fx.Calls)
        {
            string fn = c.GetProperty("fn").GetString()!;
            if (fn is "Structure.blocks" or "Structure.table_html" or "order_blocks") continue;
            int k = counts[fn] = counts.GetValueOrDefault(fn) + 1;
            string tag = $"{fn}#{k - 1}";
            switch (fn)
            {
                case "_list_table":
                {
                    string html = c.GetProperty("html").GetString()!;
                    Expect(tag, c.GetProperty("out").GetBoolean(), BlockRules.ListTable(html), diffs);
                    Expect(tag + " sparse", c.GetProperty("sparse").GetBoolean(), BlockRules.SparseTable(html), diffs);
                    break;
                }

                case "_sparse_table":
                    Expect(tag, c.GetProperty("out").GetBoolean(), BlockRules.SparseTable(c.GetProperty("html").GetString()!), diffs);
                    break;
                case "_table_columns":
                    Expect(tag, c.GetProperty("out").GetInt32(), BlockRules.TableColumns(c.GetProperty("html").GetString()!), diffs);
                    break;
                case "_grid_regions":
                {
                    Assert.Equal(0, c.GetProperty("extra").GetArrayLength());
                    var got = BlockRules.GridRegions(Rules(c.GetProperty("hr")), Rules(c.GetProperty("vr")), c.GetProperty("unit").GetDouble());
                    string g = string.Join(";", got.Select(t => $"{t.X0:R},{t.Y0:R},{t.X1:R},{t.Y1:R}"));
                    string w = string.Join(";", c.GetProperty("out").EnumerateArray().Select(t => string.Join(",", t.EnumerateArray().Select(v => v.GetDouble().ToString("R")))));
                    Expect(tag, w, g, diffs);
                    break;
                }

                case "_one_line_rows":
                case "_one_line":
                {
                    List<Seg> segs = fx.SegsOf(c);
                    List<int> ids = [.. c.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32())];
                    bool got = fn == "_one_line" ? BlockRules.OneLine(segs, ids) : BlockRules.OneLineRows(segs, ids);
                    Expect(tag, c.GetProperty("out").GetBoolean(), got, diffs);
                    break;
                }

                case "_size_median":
                {
                    List<Seg> segs = fx.SegsOf(c);
                    double got = BlockRules.SizeMedian(F32(c.GetProperty("sz")), segs, c.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()));
                    Expect(tag, c.GetProperty("out").GetDouble(), got, diffs);
                    break;
                }

                case "_block_text":
                    Expect(tag, c.GetProperty("out").GetString(), BlockRules.BlockText(fx.SegsOf(c), ToBlock(c.GetProperty("block"))), diffs);
                    break;
                default:
                    RunBlockRule(fx, fn, tag, c, diffs);
                    break;
            }
        }

        Assert.True(diffs.Count == 0, $"{doc}: {diffs.Count} differences\n" + string.Join("\n", diffs.Take(20)));
        Console.WriteLine($"{doc}: " + string.Join(", ", counts.Select(kv => $"{kv.Key} {kv.Value}")));
    }

    /// <summary>The rules on 60 random pages of special texts (page numbers, URLs, salutations, display formulas, list
    /// markers, bullet / list / sparse tables, locked blocks; text layer and OCR alike): dump_layout_synth.py.</summary>
    [Fact]
    public void BlockRulesMatchPythonOnSyntheticPages() => BlockRulesMatchPython("synth/rules");

    private static void RunBlockRule(Fixture fx, string fn, string tag, JsonElement c, List<string> diffs)
    {
        List<Block> blocks = Blocks(c.GetProperty("blocks"));
        List<Seg> segs = c.TryGetProperty("segs", out _) ? fx.SegsOf(c) : [];
        List<Block>? ret = null;
        int H = c.TryGetProperty("H", out JsonElement h) ? h.GetInt32() : 0;
        float[]? Sz() => c.GetProperty("sz").ValueKind == JsonValueKind.Null ? null : F32(c.GetProperty("sz"));
        switch (fn)
        {
            case "_stack_tables": ret = BlockRules.StackTables(blocks, segs); break;
            case "_relabel":
            {
                BlockRules.Relabel(blocks, segs, Sz(), H);
                // the HWTEXT rule (off by default), recorded on the relabelled blocks
                List<Block> copy = [.. blocks.Select(b => { var x = new Block(b.Label, [.. b.Segs], b.Box, b.Html); if (BlockRules.IsLocked(b)) BlockRules.Lock(x); return x; })];
                BlockRules.HandBlocks(copy, segs);
                SameBlocks(tag + " hand", c.GetProperty("hand"), copy, diffs);
                break;
            }

            case "_hand_blocks": BlockRules.HandBlocks(blocks, segs); break;
            case "_salutations": BlockRules.Salutations(blocks, segs); break;
            case "_page_numbers": BlockRules.PageNumbers(blocks, segs, H); break;
            case "_wide_furniture": BlockRules.WideFurniture(blocks, segs, H); break;
            case "_edge_furniture":
            {
                bool[] ok = [.. c.GetProperty("sz_ok").EnumerateArray().Select(v => v.GetBoolean())];
                List<Block> original = [.. blocks];
                BlockRules.EdgeFurniture(blocks, segs, H, bl => ok[original.IndexOf(bl)]);
                break;
            }

            case "_layer_headings": BlockRules.LayerHeadings(blocks, segs, F32(c.GetProperty("sz")), c.GetProperty("body").GetDouble()); break;
            case "_display_furniture": BlockRules.DisplayFurniture(blocks, segs, F32(c.GetProperty("sz")), c.GetProperty("body").GetDouble()); break;
            case "_list_headings": BlockRules.ListHeadings(blocks, segs); break;
            case "_display_blocks": BlockRules.DisplayBlocks(blocks, segs); break;
            case "_word_equations": BlockRules.WordEquations(blocks, segs); break;
            case "_scan_headings": BlockRules.ScanHeadings(blocks, segs); break;
            case "_glue_table_heads":
                SameBlocks(tag + " stack", c.GetProperty("stack"), BlockRules.StackTables(Blocks(c.GetProperty("blocks")), segs), diffs);
                ret = BlockRules.GlueTableHeads(blocks, segs);
                break;
            case "_demote_bullet_tables": BlockRules.DemoteBulletTables(blocks); break;
            case "_merge_tables": ret = BlockRules.MergeTables(blocks, Blocks(c.GetProperty("alt")), segs); break;
            default: throw new InvalidOperationException($"no test for {fn}");
        }

        SameBlocks(tag, c.GetProperty("after"), blocks, diffs);
        if (c.TryGetProperty("out", out JsonElement o)) SameBlocks(tag + " result", o, ret ?? [], diffs);
    }

    private static void Expect<T>(string tag, T want, T got, List<string> diffs)
    {
        if (!EqualityComparer<T>.Default.Equals(want, got)) diffs.Add($"{tag}: {got} vs Python {want}");
    }
}

/// <summary>
/// The layout area on synthetic stress pages and random inputs (tools/reference/dump_layout_synth.py): pages past
/// WordGraph's 2048-word band and tables past the 384 / 300-word bands, a right-to-left page, OCR segments, picture
/// obstacles, with stand-in models whose recorded outputs are replayed (feeds checked as for the corpus); and the pure
/// helpers (TabNet's clustering, features, decoding and HTML; OrderNet's refine / decode; graph_clusters; xy_cut) on
/// random inputs. Integers, structure and strings exactly; features within 1e-5.
/// </summary>
public class LayoutSynthTests
{
    public static TheoryData<string> Cases() => new(["big", "rtl", "ocr", "small"]);

    private static float[] F32(JsonElement e) => [.. e.EnumerateArray().Select(v => (float)v.GetDouble())];

    private static string ShowBlock(Block b) =>
        $"{b.Label} [{string.Join(",", b.Segs)}] ({string.Join(",", b.Box.Select(v => v.ToString("R")))}) html={b.Html}";

    private static string ShowJson(JsonElement b) =>
        $"{b.GetProperty("label").GetString()} [{string.Join(",", b.GetProperty("segs").EnumerateArray().Select(v => v.GetInt32()))}] " +
        $"({string.Join(",", F32(b.GetProperty("box")).Select(v => v.ToString("R")))}) " +
        $"html={(b.GetProperty("html").ValueKind == JsonValueKind.Null ? null : b.GetProperty("html").GetString())}";

    private static void Same(string tag, JsonElement want, IReadOnlyList<Block> got, List<string> diffs)
    {
        List<string> w = [.. want.EnumerateArray().Select(ShowJson)], g = [.. got.Select(ShowBlock)];
        if (w.SequenceEqual(g)) return;
        int i = 0;
        while (i < Math.Min(w.Count, g.Count) && w[i] == g[i]) i++;
        diffs.Add($"{tag}: {g.Count} blocks vs Python {w.Count}; first difference at {i}:\n  C#: {(i < g.Count ? g[i] : "-")}\n  Py: {(i < w.Count ? w[i] : "-")}");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void SyntheticPagesMatchPython(string name)
    {
        string dir = TestData.RequireFixture(Path.Combine("layout", "synth", name));
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "calls.json")));
        JsonElement root = doc.RootElement;
        List<Seg> Segs() => [.. root.GetProperty("segs").EnumerateArray().Select(LayoutTests.ToSeg)];
        var replay = new ReplayModels(Path.Combine("..", "layout", "synth", name));
        string md = replay.ModelDir;
        var tables = new TableReader(replay, Path.Combine(md, "tab.onnx"));
        var st = new Structure(replay, Path.Combine(md, "wordgraph.onnx"), tables);
        var net = new OrderNet(replay, Path.Combine(md, "order.onnx"));
        var diffs = new List<string>();
        List<Seg> page = Segs();
        foreach (JsonElement c in root.GetProperty("calls").EnumerateArray())
        {
            switch (c.GetProperty("fn").GetString())
            {
                case "Structure.blocks":
                {
                    JsonElement r = c.GetProperty("rules");
                    (float[][], float[][]) rules = ([.. r[0].EnumerateArray().Select(F32)], [.. r[1].EnumerateArray().Select(F32)]);
                    int W = c.GetProperty("W").GetInt32(), H = c.GetProperty("H").GetInt32();
                    Same("blocks", c.GetProperty("out"), st.Blocks(page, W, H, rules), diffs);
                    string?[] wg = [.. c.GetProperty("wg").EnumerateArray().Select(v => v.GetString())];
                    for (int i = 0; i < page.Count; i++)
                        if (page[i].Wg != wg[i]) diffs.Add($"wg {i}: {page[i].Wg} vs Python {wg[i]}");
                    Same("blocks_simple", c.GetProperty("simple"), Layout.BlocksSimple(Segs(), W, H), diffs);
                    break;
                }

                case "Structure.table_html":
                {
                    List<Seg> ts = [.. c.GetProperty("segs_idx").EnumerateArray().Select(v => page[v.GetInt32()])];
                    string? g = st.TableHtml(ts), w = c.GetProperty("out").GetString();
                    if (g != w) diffs.Add($"table_html:\n  C#: {g}\n  Py: {w}");
                    string? g2 = tables.Read(ts), w2 = c.GetProperty("tables").GetString();
                    if (g2 != w2) diffs.Add($"TableReader:\n  C#: {g2}\n  Py: {w2}");
                    break;
                }

                case "order_blocks":
                {
                    List<Block> blocks = [.. c.GetProperty("blocks").EnumerateArray().Select(b => new Block(b.GetProperty("label").GetString()!,
                        [.. b.GetProperty("segs").EnumerateArray().Select(v => v.GetInt32())], F32(b.GetProperty("box"))))];
                    JsonElement ob = c.GetProperty("obstacles");
                    List<float[]>? obst = ob.ValueKind == JsonValueKind.Null ? null : [.. ob.EnumerateArray().Select(F32)];
                    List<Block> got = Layout.OrderBlocks(blocks, page, c.GetProperty("W").GetInt32(), c.GetProperty("H").GetInt32(),
                        c.GetProperty("net").GetBoolean() ? net : null, obst);
                    string g = string.Join(",", got.Select(b => blocks.IndexOf(b)));
                    string w = string.Join(",", c.GetProperty("out").EnumerateArray().Select(v => v.GetInt32()));
                    if (g != w) diffs.Add($"order (net {c.GetProperty("net").GetBoolean()}, obstacles {obst is not null}): {g}\n  Python: {w}");
                    break;
                }
            }
        }

        Assert.True(diffs.Count == 0, $"{name}: {diffs.Count} differences\n" + string.Join("\n", diffs.Take(10)));
        Assert.True(replay.Mismatches.Count == 0, "feeds differ from Python's:\n" + string.Join("\n", replay.Mismatches.Take(40)));
        LayoutTests.AssertConsumed(replay, name);
        Console.WriteLine($"{name}: worst feed error {string.Join(", ", replay.MaxFeedError.Select(kv => $"{kv.Key} {kv.Value:G3}"))}");
    }

    [Fact]
    public void PureHelpersMatchPython()
    {
        string p = TestData.RequireFixture(Path.Combine("layout", "synth", "pure.json"));
        using var doc = JsonDocument.Parse(File.ReadAllText(p));
        var diffs = new List<string>();
        int k = 0;
        static string Groups(IEnumerable<IEnumerable<int>> g) => string.Join("|", g.Select(x => string.Join(",", x)));
        static string GroupsJ(JsonElement e) => string.Join("|", e.EnumerateArray().Select(x => string.Join(",", x.EnumerateArray().Select(v => v.GetInt32()))));
        foreach (JsonElement c in doc.RootElement.EnumerateArray())
        {
            string fn = c.GetProperty("fn").GetString()!;
            string tag = $"{fn}#{k++}";
            switch (fn)
            {
                case "tn_clusters":
                {
                    int n = c.GetProperty("n").GetInt32();
                    float[] pf = F32(c.GetProperty("p"));
                    var m = new double[n, n];
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++) m[i, j] = pf[i * n + j];
                    string g = Groups(TabNet.Clusters(m, 0.5)), w = GroupsJ(c.GetProperty("out"));
                    if (g != w) diffs.Add($"{tag}: {g} vs Python {w}");
                    break;
                }

                case "refine":
                {
                    int n = c.GetProperty("n").GetInt32();
                    float[] s = F32(c.GetProperty("S"));
                    List<int> start = [.. c.GetProperty("start").EnumerateArray().Select(v => v.GetInt32())];
                    var rank = new long[n];
                    for (int i = 0; i < n; i++) rank[start[i]] = i;
                    string g = string.Join(",", OrderNet.Refine(s, n, start, 0.0)), w = string.Join(",", c.GetProperty("out").EnumerateArray().Select(v => v.GetInt32()));
                    if (g != w) diffs.Add($"{tag}: {g} vs Python {w}");
                    g = string.Join(",", OrderNet.Decode(s, n, rank));
                    w = string.Join(",", c.GetProperty("decode").EnumerateArray().Select(v => v.GetInt32()));
                    if (g != w) diffs.Add($"{tag} decode: {g} vs Python {w}");
                    break;
                }

                case "graph_clusters":
                {
                    int n = c.GetProperty("n").GetInt32();
                    List<(long, long, double, long)> pairs = [.. c.GetProperty("pairs").EnumerateArray()
                        .Select(e => (e[0].GetInt64(), e[1].GetInt64(), e[2].GetDouble(), e[3].GetInt64()))];
                    JsonElement mj = c.GetProperty("members");
                    List<IReadOnlyList<int>>? members = mj.ValueKind == JsonValueKind.Null ? null
                        : [.. mj.EnumerateArray().Select(x => (IReadOnlyList<int>)[.. x.EnumerateArray().Select(v => v.GetInt32())])];
                    string g = Groups(WordGraph.GraphClusters(n, pairs, 0.5, members)), w = GroupsJ(c.GetProperty("out"));
                    if (g != w) diffs.Add($"{tag}: {g} vs Python {w}");
                    break;
                }

                case "xy_cut":
                {
                    float[][] boxes = [.. c.GetProperty("boxes").EnumerateArray().Select(F32)];
                    var splits = new List<Layout.Split>();
                    string g = string.Join(",", Layout.XyCut(boxes, c.GetProperty("unit").GetDouble(), c.GetProperty("rtl").GetBoolean(), splits));
                    string w = string.Join(",", c.GetProperty("out").EnumerateArray().Select(v => v.GetInt32()));
                    if (g != w) diffs.Add($"{tag}: {g} vs Python {w}");
                    g = string.Join(";", splits.Select(s => $"{string.Join(",", s.First)}/{string.Join(",", s.Second)}/{s.Axis}/{s.Width:R}"));
                    w = string.Join(";", c.GetProperty("splits").EnumerateArray().Select(s =>
                        $"{string.Join(",", s[0].EnumerateArray().Select(v => v.GetInt32()))}/{string.Join(",", s[1].EnumerateArray().Select(v => v.GetInt32()))}/{s[2].GetInt32()}/{s[3].GetDouble():R}"));
                    if (g != w) diffs.Add($"{tag} splits: {g} vs Python {w}");
                    break;
                }

                case "segment_words":
                {
                    float[][] boxes = [.. c.GetProperty("boxes").EnumerateArray().Select(F32)];
                    var (line, seg, pos, nseg) = WordGraph.SegmentWords(boxes);
                    string g = string.Join("/", new[] { line, seg, pos, nseg }.Select(a => string.Join(",", a)));
                    string w = string.Join("/", c.GetProperty("out").EnumerateArray().Select(a => string.Join(",", a.EnumerateArray().Select(v => v.GetInt64()))));
                    if (g != w) diffs.Add($"{tag}: {g} vs Python {w}");
                    break;
                }

                case "tabnet":
                {
                    List<TabWord> words = [.. c.GetProperty("words").EnumerateArray().Select(x =>
                        new TabWord(x[0].GetDouble(), x[1].GetDouble(), x[2].GetDouble(), x[3].GetDouble(), x[4].GetString()!))];
                    int n = words.Count;
                    var (f, ids, u) = TabNet.Features(words);
                    Close(tag + " feats", F32(c.GetProperty("feats")), f, 1e-5f, diffs);
                    if (!ids.SequenceEqual(c.GetProperty("ids").EnumerateArray().Select(v => v.GetInt64()))) diffs.Add($"{tag}: shape ids differ");
                    Close(tag + " pairf", F32(c.GetProperty("pairf")), TabNet.PairFeatures(u, n), 1e-5f, diffs);
                    TableStructure st = TabNet.Decode(words, F32(c.GetProperty("pair")), F32(c.GetProperty("node")));
                    string g = string.Join("|", st.Cells.Select(x => $"{x.R0},{x.R1},{x.C0},{x.C1},[{string.Join(",", x.Words)}],{x.Head},{x.Prh}")) + $"/{st.NRow}/{st.NCol}";
                    string w = string.Join("|", c.GetProperty("decode").EnumerateArray().Select(x =>
                        $"{x[0].GetInt32()},{x[1].GetInt32()},{x[2].GetInt32()},{x[3].GetInt32()},[{string.Join(",", x[4].EnumerateArray().Select(v => v.GetInt32()))}],{x[5].GetBoolean()},{x[6].GetBoolean()}"))
                        + $"/{c.GetProperty("nrow").GetInt32()}/{c.GetProperty("ncol").GetInt32()}";
                    if (g != w) diffs.Add($"{tag} decode:\n  C#: {g}\n  Py: {w}");
                    string h = TabNet.Html(words, st);
                    if (h != c.GetProperty("html").GetString()) diffs.Add($"{tag} html:\n  C#: {h}\n  Py: {c.GetProperty("html").GetString()}");
                    break;
                }
            }
        }

        Assert.True(diffs.Count == 0, $"{diffs.Count} differences\n" + string.Join("\n", diffs.Take(20)));
    }

    private static void Close(string tag, float[] want, float[] got, float tol, List<string> diffs)
    {
        if (want.Length != got.Length)
        {
            diffs.Add($"{tag}: {got.Length} values vs Python {want.Length}");
            return;
        }

        for (int i = 0; i < want.Length; i++)
            if (!(MathF.Abs(want[i] - got[i]) <= tol))
            {
                diffs.Add($"{tag}: [{i}] {got[i]:R} vs Python {want[i]:R}");
                return;
            }
    }
}
