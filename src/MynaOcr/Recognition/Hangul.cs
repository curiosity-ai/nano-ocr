namespace MynaOcr;

/// <summary>
/// Port of <c>hangul.py</c>: repair of malformed Hangul jamo runs in the C recognizer's greedy emissions, from the
/// line's top-k scores (see the Python module for the rules). <c>MYNA_HANGUL</c> is on by default.
/// </summary>
public static class Hangul
{
    /// <summary><c>hangul.LEAD_P</c>.</summary>
    public const double LeadP = 0.02;

    // np.log(LEAD_P): numpy's float64 log of 0.02 equals math.log(0.02) (checked), which Math.Log is on glibc
    private static readonly double LogLeadP = Math.Log(LeadP);

    private const string Ieung = "\u110B", IV = "\u1175";

    private static readonly Dictionary<(string, string), string> Compound = new()
    {
        [("\u1169", "\u1161")] = "\u116A", [("\u1169", "\u1162")] = "\u116B", [("\u1169", "\u1175")] = "\u116C",
        [("\u116E", "\u1165")] = "\u116F", [("\u116E", "\u1166")] = "\u1170", [("\u116E", "\u1175")] = "\u1171",
        [("\u1173", "\u1175")] = "\u1174",
    };

    /// <summary><c>hangul.T2L</c>: a trailing consonant as the same consonant leading the next syllable.</summary>
    private static readonly Dictionary<string, string> T2L = BuildT2L();

    private static Dictionary<string, string> BuildT2L()
    {
        int[] j = [0, 1, -1, 2, -1, -1, 3, 5, -1, -1, -1, -1, -1, -1, -1, 6, 7, -1, 9, 10, 11, 12, 14, 15, 16, 17, 18];
        var d = new Dictionary<string, string>();
        for (int i = 0; i < j.Length; i++)
            if (0x1100 + j[i] >= 0x1100) d[((char)(0x11A8 + i)).ToString()] = ((char)(0x1100 + j[i])).ToString();
        return d;
    }

    /// <summary><c>hangul.kind</c>: "L", "V", "T" or "".</summary>
    public static string Kind(string c)
    {
        if (PyText.Len(c) != 1) return "";
        int o = PyText.Ord(c);
        return o is >= 0x1100 and <= 0x1112 ? "L" : o is >= 0x1161 and <= 0x1175 ? "V" : o is >= 0x11A8 and <= 0x11C2 ? "T" : "";
    }

    /// <summary><c>hangul.Repair</c>.</summary>
    public sealed class Repair
    {
        private readonly IReadOnlyList<string> _chars;
        private readonly bool[] _isL, _isV;

        public Repair(IReadOnlyList<string> chars)
        {
            _chars = chars;
            _isL = new bool[chars.Count + 1];
            _isV = new bool[chars.Count + 1];
            for (int i = 0; i < chars.Count; i++)
            {
                string k = Kind(chars[i]);
                _isL[i + 1] = k == "L";
                _isV[i + 1] = k == "V";
            }
        }

        /// <summary><c>Repair._best</c>: best class of <paramref name="mask"/> in the top K of frames a..b-1.</summary>
        private (string? Char, double LogP) Best(TopK top, int a, int b, bool[] mask)
        {
            string? best = null;
            double bv = -1e9;
            for (int t = Math.Max(a, 0); t < Math.Min(b, top.T); t++)
            {
                for (int i = 0; i < top.K; i++)
                {
                    long c = top.Index(t, i);
                    double v = top.Value(t, i);
                    if (c > 0 && c < mask.Length && mask[c] && v > bv)
                    {
                        best = _chars[(int)c - 1];
                        bv = v;
                    }
                }
            }

            return (best, bv);
        }

        /// <summary><c>Repair.fix(seq, cs, xs, fr, topv, topi)</c>.</summary>
        public (List<string> Seq, List<double> Cs, List<double> Xs, List<int> Fr) Fix(
            List<string> seq0, List<double> cs0, List<double> xs0, List<int> fr0, TopK top)
        {
            if (!seq0.Any(c => Kind(c).Length > 0)) return (seq0, cs0, xs0, fr0);
            var seq = new List<string>(seq0);
            var cs = new List<double>(cs0);
            var xs = new List<double>(xs0);
            var fr = new List<int>(fr0);

            void Ins(int i, string c, int t)
            {
                seq.Insert(i, c);
                cs.Insert(i, cs.Count > 0 ? cs[Math.Min(i, cs.Count - 1)] : 0.0);
                int j = Math.Min(i, xs.Count - 1);
                xs.Insert(i, xs.Count > 0 ? xs[j] : 0.0);
                fr.Insert(i, t);
            }

            void Del(int i)
            {
                seq.RemoveAt(i);
                cs.RemoveAt(i);
                xs.RemoveAt(i);
                fr.RemoveAt(i);
            }

            int i = 0;
            while (i < seq.Count)
            {
                string k = Kind(seq[i]);
                string prev = i > 0 ? Kind(seq[i - 1]) : "";
                if (k == "V")
                {
                    if (prev == "V")
                    {
                        string? m = Compound.GetValueOrDefault((seq[i - 1], seq[i]));
                        if (m is not null || seq[i - 1] == seq[i])
                        {
                            if (m is not null) seq[i - 1] = m;
                            Del(i);
                            continue;
                        }
                    }

                    if (prev != "L")
                    {
                        string p = i > 0 ? seq[i - 1] : "";
                        int t0 = i > 0 ? fr[i - 1] + 1 : 0;
                        (string? Char, double LogP) c = default;
                        if (prev == "T" && T2L.ContainsKey(seq[i - 1]) && i > 1 && Kind(seq[i - 2]) is "V" or "T")
                        {
                            seq[i - 1] = T2L[seq[i - 1]];
                        }
                        else if (p.Length > 0 && Core.PyUnicode.IsAscii(p) && Core.PyUnicode.IsAlnum(p)
                                 && (c = Best(top, fr[i - 1], fr[i - 1] + 1, _isL)).Char is not null && c.LogP >= LogLeadP)
                        {
                            seq[i - 1] = c.Char;
                        }
                        else
                        {
                            var (bc, _) = Best(top, t0, fr[i], _isL);
                            Ins(i, bc ?? Ieung, Math.Max(t0, fr[i] - 1));
                            i++;
                        }
                    }
                }
                else if (k == "T")
                {
                    string nxt = i + 1 < seq.Count ? Kind(seq[i + 1]) : "";
                    if (prev == "L")
                    {
                        var (own, ov) = Best(top, fr[i], fr[i] + 1, _isV);
                        if (nxt == "T" && own is not null && ov >= LogLeadP)
                        {
                            seq[i] = own;
                        }
                        else
                        {
                            var (bc, _) = Best(top, fr[i - 1], fr[i] + 1, _isV);
                            Ins(i, bc ?? IV, fr[i - 1]);
                            i++;
                        }
                    }
                    else if (nxt == "V" && T2L.ContainsKey(seq[i]) && prev != "V")
                    {
                        seq[i] = T2L[seq[i]];
                    }
                    else if (prev == "T")
                    {
                        if (seq[i - 1] == seq[i] || nxt != "V")
                        {
                            Del(i);
                            continue;
                        }
                    }
                }
                else if (k == "L")
                {
                    string nxt = i + 1 < seq.Count ? Kind(seq[i + 1]) : "";
                    if (nxt != "V")
                    {
                        int b = i + 1 < seq.Count ? fr[i + 1] : top.T;
                        var (bc, _) = Best(top, fr[i], b, _isV);
                        if (bc is not null)
                        {
                            Ins(i + 1, bc, fr[i]);
                            i++;
                        }
                    }
                }

                i++;
            }

            return (seq, cs, xs, fr);
        }
    }
}
