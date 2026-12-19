namespace MynaOcr;

/// <summary>
/// Port of Python's <c>difflib.SequenceMatcher(None, a, b, autojunk=False)</c>: <c>get_matching_blocks</c> and
/// <c>get_opcodes</c> over sequences of strings, with CPython's exact tie-breaking (no junk, no popular elements).
/// </summary>
internal sealed class SequenceMatcher
{
    private readonly IReadOnlyList<string> _a, _b;
    private readonly Dictionary<string, List<int>> _b2j = new(StringComparer.Ordinal);

    public SequenceMatcher(IReadOnlyList<string> a, IReadOnlyList<string> b, bool autojunk = false)
    {
        _a = a;
        _b = b;
        for (int i = 0; i < b.Count; i++)
        {
            if (!_b2j.TryGetValue(b[i], out var l)) _b2j[b[i]] = l = [];
            l.Add(i);
        }

        // autojunk: with 200+ elements in b, elements more frequent than 1% (+1) are "popular" and dropped from b2j
        if (autojunk && b.Count >= 200)
        {
            int ntest = b.Count / 100 + 1;
            foreach (string k in _b2j.Where(kv => kv.Value.Count > ntest).Select(kv => kv.Key).ToList()) _b2j.Remove(k);
        }
    }

    /// <summary><c>find_longest_match(alo, ahi, blo, bhi)</c> -> (i, j, size).</summary>
    public (int I, int J, int K) FindLongestMatch(int alo, int ahi, int blo, int bhi)
    {
        int besti = alo, bestj = blo, bestsize = 0;
        var j2len = new Dictionary<int, int>();
        for (int i = alo; i < ahi; i++)
        {
            var newj2len = new Dictionary<int, int>();
            if (_b2j.TryGetValue(_a[i], out var js))
            {
                foreach (int j in js)
                {
                    if (j < blo) continue;
                    if (j >= bhi) break;
                    int k = newj2len[j] = j2len.GetValueOrDefault(j - 1) + 1;
                    if (k > bestsize)
                    {
                        besti = i - k + 1;
                        bestj = j - k + 1;
                        bestsize = k;
                    }
                }
            }

            j2len = newj2len;
        }

        while (besti > alo && bestj > blo && _a[besti - 1] == _b[bestj - 1])
        {
            besti--;
            bestj--;
            bestsize++;
        }

        while (besti + bestsize < ahi && bestj + bestsize < bhi && _a[besti + bestsize] == _b[bestj + bestsize])
            bestsize++;
        return (besti, bestj, bestsize);
    }

    /// <summary><c>get_matching_blocks()</c>.</summary>
    public List<(int I, int J, int K)> GetMatchingBlocks()
    {
        int la = _a.Count, lb = _b.Count;
        var queue = new List<(int, int, int, int)> { (0, la, 0, lb) };
        var blocks = new List<(int I, int J, int K)>();
        while (queue.Count > 0)
        {
            var (alo, ahi, blo, bhi) = queue[^1];
            queue.RemoveAt(queue.Count - 1);
            var x = FindLongestMatch(alo, ahi, blo, bhi);
            var (i, j, k) = x;
            if (k > 0)
            {
                blocks.Add(x);
                if (alo < i && blo < j) queue.Add((alo, i, blo, j));
                if (i + k < ahi && j + k < bhi) queue.Add((i + k, ahi, j + k, bhi));
            }
        }

        blocks.Sort();
        int i1 = 0, j1 = 0, k1 = 0;
        var nonAdjacent = new List<(int, int, int)>();
        foreach (var (i2, j2, k2) in blocks)
        {
            if (i1 + k1 == i2 && j1 + k1 == j2)
            {
                k1 += k2;
            }
            else
            {
                if (k1 > 0) nonAdjacent.Add((i1, j1, k1));
                (i1, j1, k1) = (i2, j2, k2);
            }
        }

        if (k1 > 0) nonAdjacent.Add((i1, j1, k1));
        nonAdjacent.Add((la, lb, 0));
        return nonAdjacent;
    }

    /// <summary><c>get_opcodes()</c>: (tag, i1, i2, j1, j2).</summary>
    public List<(string Tag, int I1, int I2, int J1, int J2)> GetOpcodes()
    {
        int i = 0, j = 0;
        var answer = new List<(string, int, int, int, int)>();
        foreach (var (ai, bj, size) in GetMatchingBlocks())
        {
            string tag = i < ai && j < bj ? "replace" : i < ai ? "delete" : j < bj ? "insert" : "";
            if (tag.Length > 0) answer.Add((tag, i, ai, j, bj));
            (i, j) = (ai + size, bj + size);
            if (size > 0) answer.Add(("equal", ai, i, bj, j));
        }

        return answer;
    }
}
