namespace MynaOcr;

/// <summary>
/// Port of <c>charlm.py</c>: CJK look-alike correction with a character bigram LM over the C recognizer's top-k
/// scores. Substitutions only.
/// </summary>
public sealed class CharLM
{
    /// <summary><c>charlm.LAM</c>.</summary>
    public const double Lam = 0.5;
    /// <summary><c>charlm.CONF</c>.</summary>
    public const double Conf = 0.95;
    /// <summary><c>charlm.GAIN</c>.</summary>
    public const double Gain = 1.0;
    /// <summary><c>charlm.ALPHA</c>.</summary>
    public const double Alpha = 5.0;

    private readonly long[] _bk;
    private readonly long[] _bc;
    private readonly Dictionary<long, long> _uni;
    private readonly double _n;
    private readonly double _v;
    private readonly IReadOnlyList<string> _chars;

    /// <summary><c>CharLM(path, chars)</c>: <c>charlm_C.npz</c> (uni_k, uni_c, bi_k, bi_c).</summary>
    public CharLM(string path, IReadOnlyList<string> chars)
    {
        var z = NpyArray.LoadNpz(path);
        long[] uk = z["uni_k"].Longs!, uc = z["uni_c"].Longs!;
        _bk = z["bi_k"].Longs!;
        _bc = z["bi_c"].Longs!;
        long sum = 0;
        foreach (long c in uc) sum += c;
        _n = sum;
        _v = uk.Length + 1;
        _uni = new Dictionary<long, long>(uk.Length);
        for (int i = 0; i < uk.Length; i++) _uni[uk[i]] = uc[i];
        _chars = chars;
    }

    /// <summary><c>charlm.ideo</c>.</summary>
    public static bool Ideo(string? c) => c is not null && PyText.Len(c) == 1 && PyText.Ord(c) is >= 0x3400 and <= 0x9FFF;

    private long Bi(string a, string b)
    {
        long k = ((long)PyText.Ord(a) << 21) | (long)PyText.Ord(b);
        int i = Array.BinarySearch(_bk, k);   // bi_k is sorted and unique: np.searchsorted + equality
        return i >= 0 ? _bc[i] : 0;
    }

    /// <summary><c>CharLM.lp(a, b)</c>: log P(b | a), interpolated with the add-one unigram.</summary>
    public double Lp(string? a, string b)
    {
        double pu = (_uni.GetValueOrDefault(PyText.Ord(b)) + 1.0) / (_n + _v);
        if (a is null || !Ideo(a)) return Math.Log(pu);
        long ca = _uni.GetValueOrDefault(PyText.Ord(a));
        return Math.Log((Bi(a, b) + Alpha * pu) / (ca + Alpha));
    }

    /// <summary><c>CharLM.fix(seq, cs, frames, topv, topi)</c> -> (seq, changed).</summary>
    public (List<string> Seq, bool Changed) Fix(List<string> seq, List<double> cs, List<int> frames, TopK top)
    {
        var outp = new List<string>(seq);
        bool changed = false;
        for (int j = 0; j < seq.Count; j++)
        {
            string c = seq[j];
            if (!Ideo(c) || cs[j] >= Conf) continue;
            int t = frames[j];
            string? prev = j > 0 ? outp[j - 1] : null;
            string? nxt = j + 1 < seq.Count ? seq[j + 1] : null;
            string best = c;
            double? bs = null, @base = null;
            for (int i = 0; i < top.K; i++)
            {
                long cls = top.Index(t, i);
                double v = top.Value(t, i);
                if (cls <= 0 || cls > _chars.Count) continue;
                string a = _chars[(int)cls - 1];
                if (!Ideo(a)) continue;
                double s = v + Lam * (Lp(prev, a) + (!string.IsNullOrEmpty(nxt) && Ideo(nxt) ? Lp(a, nxt) : 0.0));
                if (a == c) @base = s;
                if (bs is null || s > bs)
                {
                    best = a;
                    bs = s;
                }
            }

            if (@base is not null && best != c && bs >= @base + Gain)
            {
                outp[j] = best;
                changed = true;
            }
        }

        return (outp, changed);
    }
}
