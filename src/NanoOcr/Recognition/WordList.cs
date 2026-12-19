using System.Collections;
using System.Text;

namespace NanoOcr;

/// <summary>
/// A lexicon's word set: the words byte-sorted as UTF-8 in one blob, searched by bisection. Python keeps the same keys
/// in marisa tries (<c>lexicon_L.lx.marisa</c>, <c>lexicon_W.marisa</c>); the tries' key sets are exactly the
/// front-coded lists shipped beside them (<c>*.words.fc16.npz</c>), and the common-word trie is exactly the words the
/// <c>*.flags.npy</c> marks (checked word for word on the released folder), so membership (<c>w in trie</c>) and prefix
/// tests (<c>has_keys_with_prefix</c>) answer the same. Comparison is on UTF-8 bytes, which is code-point order, as in
/// marisa.
/// </summary>
public sealed class WordList : IReadOnlySet<string>
{
    private readonly byte[] _blob;
    private readonly int[] _off;     // word i is _blob[_off[i] .. _off[i + 1])
    private readonly byte[]? _flags; // non-null: the set holds only the flagged words

    private WordList(byte[] blob, int[] off, byte[]? flags)
    {
        _blob = blob;
        _off = off;
        _flags = flags;
        Count = flags is null ? off.Length - 1 : flags.Count(f => f != 0);
    }

    /// <summary>Number of words in the set.</summary>
    public int Count { get; }

    /// <summary>The same words restricted to those <paramref name="flags"/> marks (one byte per word).</summary>
    internal WordList Subset(byte[] flags)
    {
        if (flags.Length != _off.Length - 1) throw new InvalidDataException("flags do not match the word list");
        return new WordList(_blob, _off, flags);
    }

    /// <summary>
    /// Decodes <c>lexicon._front_code</c>'s list: blocks of B words, each entry a varint common-prefix length with
    /// the previous word (0 at a block head), a varint suffix length and the suffix.
    /// </summary>
    internal static WordList FromFrontCoded(string npz)
    {
        var z = NpyArray.LoadNpz(npz);
        byte[] fc = z["fc"].Bytes!;
        long[] boff = z["boff"].Longs!;
        int B = (int)z["B"].Scalar;
        int nw = (int)z["nw"].Scalar;
        var off = new int[nw + 1];
        var blob = new List<byte>(fc.Length * 2);
        int pos = 0, prevStart = 0;
        for (int i = 0; i < nw; i++)
        {
            if (i % B == 0) pos = (int)boff[i / B];
            int l = VarInt(fc, ref pos), n = VarInt(fc, ref pos);
            int start = blob.Count;
            for (int k = 0; k < l; k++) blob.Add(blob[prevStart + k]);
            for (int k = 0; k < n; k++) blob.Add(fc[pos + k]);
            pos += n;
            off[i] = start;
            prevStart = start;
        }

        off[nw] = blob.Count;
        return new WordList([.. blob], off, null);
    }

    /// <summary><c>lexicon._sorted_blob</c>: the words (duplicates dropped, as a trie holds them) byte-sorted.</summary>
    internal static WordList FromWords(IEnumerable<string> words)
    {
        var enc = words.Select(w => Encoding.UTF8.GetBytes(w)).ToList();
        enc.Sort((a, b) => a.AsSpan().SequenceCompareTo(b));
        var blob = new List<byte>();
        var off = new List<int>();
        byte[]? prev = null;
        foreach (byte[] e in enc)
        {
            if (prev is not null && prev.AsSpan().SequenceEqual(e)) continue;
            off.Add(blob.Count);
            blob.AddRange(e);
            prev = e;
        }

        off.Add(blob.Count);
        return new WordList([.. blob], [.. off], null);
    }

    private static int VarInt(byte[] b, ref int pos)
    {
        int v = 0, shift = 0;
        while (true)
        {
            byte x = b[pos++];
            v |= (x & 127) << shift;
            shift += 7;
            if ((x & 128) == 0) return v;
        }
    }

    private ReadOnlySpan<byte> Word(int i) => _blob.AsSpan(_off[i], _off[i + 1] - _off[i]);

    /// <summary>First index whose word is >= <paramref name="key"/> (bytewise).</summary>
    private int LowerBound(ReadOnlySpan<byte> key)
    {
        int lo = 0, hi = _off.Length - 1;
        while (lo < hi)
        {
            int mid = (lo + hi) >>> 1;
            if (Word(mid).SequenceCompareTo(key) < 0) lo = mid + 1;
            else hi = mid;
        }

        return lo;
    }

    /// <summary><c>w in trie</c>.</summary>
    public bool Contains(string item)
    {
        Span<byte> buf = item.Length <= 128 ? stackalloc byte[512] : new byte[Encoding.UTF8.GetMaxByteCount(item.Length)];
        int n = Encoding.UTF8.GetBytes(item, buf);
        ReadOnlySpan<byte> key = buf[..n];
        int i = LowerBound(key);
        return i < _off.Length - 1 && Word(i).SequenceEqual(key) && (_flags is null || _flags[i] != 0);
    }

    /// <summary><c>trie.has_keys_with_prefix(p)</c> (on the whole list; not defined for a flagged subset).</summary>
    public bool HasKeysWithPrefix(string prefix)
    {
        if (_flags is not null) throw new NotSupportedException("prefix search on a flagged subset");
        Span<byte> buf = prefix.Length <= 128 ? stackalloc byte[512] : new byte[Encoding.UTF8.GetMaxByteCount(prefix.Length)];
        int n = Encoding.UTF8.GetBytes(prefix, buf);
        ReadOnlySpan<byte> key = buf[..n];
        int i = LowerBound(key);
        return i < _off.Length - 1 && Word(i).StartsWith(key);
    }

    public IEnumerator<string> GetEnumerator()
    {
        for (int i = 0; i < _off.Length - 1; i++)
            if (_flags is null || _flags[i] != 0)
                yield return Encoding.UTF8.GetString(Word(i));
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    private HashSet<string> Materialize(IEnumerable<string> other) => other as HashSet<string> ?? new HashSet<string>(other, StringComparer.Ordinal);

    public bool IsProperSubsetOf(IEnumerable<string> other) => new HashSet<string>(this, StringComparer.Ordinal).IsProperSubsetOf(other);
    public bool IsProperSupersetOf(IEnumerable<string> other) { var o = Materialize(other); return o.All(Contains) && o.Count < Count; }
    public bool IsSubsetOf(IEnumerable<string> other) => new HashSet<string>(this, StringComparer.Ordinal).IsSubsetOf(other);
    public bool IsSupersetOf(IEnumerable<string> other) => other.All(Contains);
    public bool Overlaps(IEnumerable<string> other) => other.Any(Contains);
    public bool SetEquals(IEnumerable<string> other) { var o = Materialize(other); return o.Count == Count && o.All(Contains); }
}
