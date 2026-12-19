// SLANet_plus on MynaOcr.Onnx: encoder -> step (looped here while its condition holds) -> post.
//   SlanetProbe SPLIT_DIR X.bin OUT_PREFIX [runs] [threads]
// X.bin: float32 [1, 3, 488, 488] little-endian.  Writes OUT_PREFIX.loc.bin (fetch_name_0) and OUT_PREFIX.probs.bin
// (fetch_name_1) as float32, and prints the step count, the shapes and the time per stage.
using System.Diagnostics;
using System.Text.Json;
using MynaOcr.Onnx;

string dir = args[0];
float[] x = new float[3 * 488 * 488];
Buffer.BlockCopy(File.ReadAllBytes(args[1]), 0, x, 0, x.Length * 4);
int runs = args.Length > 3 ? int.Parse(args[3]) : 1;
int threads = args.Length > 4 ? int.Parse(args[4]) : Environment.ProcessorCount;
using var scope = MynaOcr.Core.Parallelism.Use(threads);
using var meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "loop.json")));
string[] Arr(string k) => meta.RootElement.GetProperty(k).EnumerateArray().Select(e => e.GetString()!).ToArray();
string[] loopIn = Arr("loop_inputs"), loopOut = Arr("loop_outputs"), bodyIn = Arr("body_inputs"), bodyOuter = Arr("body_outer"), postIn = Arr("post_inputs");

var sw = Stopwatch.StartNew();
var enc = new InferenceSession(Path.Combine(dir, "encoder.onnx"));
var step = new InferenceSession(Path.Combine(dir, "step.onnx"));
var post = new InferenceSession(Path.Combine(dir, "post.onnx"));
Console.WriteLine($"load {sw.ElapsedMilliseconds} ms");

Tensor[] result = [];
for (int run = 0; run < runs; run++)
{
    sw.Restart();
    var encOut = enc.Run(new Dictionary<string, Tensor> { ["x"] = Tensor.FromFloats(x, 1, 3, 488, 488) });
    var ev = enc.OutputNames.Select((n, i) => (n, i)).ToDictionary(p => p.n, p => encOut[p.i]);
    double tEnc = sw.Elapsed.TotalMilliseconds;
    Tensor cond = ev[loopIn[0]];
    var carried = loopIn.Skip(1).Select(n => ev[n]).ToArray();
    int it = 0;
    static bool Holds(Tensor c) => c.Type == ElementType.Bool ? c.Bools[0] : c.ToLongArray()[0] != 0;
    while (Holds(cond))
    {
        var feed = new Dictionary<string, Tensor>(StringComparer.Ordinal)
        {
            [bodyIn[0]] = Tensor.FromLongs([it], 1),
            [bodyIn[1]] = cond,
        };
        for (int k = 0; k < carried.Length; k++) feed[bodyIn[2 + k]] = carried[k];
        foreach (string n in bodyOuter) feed[n] = ev[n];
        var r = step.Run(feed);
        cond = r[0];
        carried = r.Skip(1).ToArray();
        it++;
        if (it > 600) throw new InvalidOperationException("loop did not stop");
    }
    double tLoop = sw.Elapsed.TotalMilliseconds - tEnc;
    var fin = loopOut.Select((n, i) => (n, i)).ToDictionary(p => p.n, p => carried[p.i]);
    result = post.Run(postIn.ToDictionary(n => n, n => fin[n]));
    Console.WriteLine($"run {run}: steps {it}, encoder {tEnc:F1} ms, decoder loop {tLoop:F1} ms, total {sw.Elapsed.TotalMilliseconds:F1} ms; "
        + string.Join(", ", post.OutputNames.Select((n, i) => $"{n} [{string.Join(",", result[i].Shape)}]")));
}
for (int i = 0; i < result.Length; i++)
{
    float[] v = result[i].ToFloatArray();
    byte[] b = new byte[v.Length * 4];
    Buffer.BlockCopy(v, 0, b, 0, b.Length);
    File.WriteAllBytes(args[2] + (i == 0 ? ".loc.bin" : ".probs.bin"), b);
}
