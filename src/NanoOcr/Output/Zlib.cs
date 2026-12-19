namespace NanoOcr;

/// <summary>
/// Python's <c>zlib.compress(data, level)</c> for levels 4-9, byte for byte: a port of zlib 1.3's <c>deflate</c>
/// (<c>deflate_slow</c>, <c>longest_match</c>, <c>fill_window</c>) and <c>trees.c</c> (Huffman tree construction and block
/// emission), with the defaults <c>compress2</c> uses (window bits 15, memLevel 8, the default strategy) and all input
/// given at once with <c>Z_FINISH</c>, as CPython's <c>zlib.compress</c> calls it. .NET's own <c>ZLibStream</c> is zlib-ng,
/// which writes different (equally valid) streams; the searchable PDF's bytes depend on these, so the port is used there.
/// </summary>
/// <remarks>
/// Levels 0-3 (<c>deflate_stored</c>, <c>deflate_fast</c>) are not ported: export.py compresses at level 6 only.
/// The window is read past the lookahead exactly as zlib reads it (zeroed by the <c>high_water</c> logic, or holding
/// slid-out data), which can decide a match's start at the end of the input.
/// </remarks>
public static class Zlib
{
    private const int MinMatch = 3, MaxMatch = 258;
    private const int WBits = 15, WSize = 1 << WBits, WMask = WSize - 1;
    private const int HashBits = 15, HashSize = 1 << HashBits, HashMask = HashSize - 1, HashShift = (HashBits + MinMatch - 1) / MinMatch;
    private const int MinLookahead = MaxMatch + MinMatch + 1, MaxDist = WSize - MinLookahead;
    private const int WindowSize = 2 * WSize, WinInit = MaxMatch;
    private const int LitBufSize = 1 << (8 + 6), SymEnd = (LitBufSize - 1) * 3;
    private const int TooFar = 4096;
    private const int Literals = 256, LengthCodes = 29, LCodes = Literals + 1 + LengthCodes, DCodes = 30, BlCodes = 19;
    private const int HeapSize = 2 * LCodes + 1, MaxBits = 15, MaxBlBits = 7, EndBlock = 256;
    private const int Rep3_6 = 16, Repz3_10 = 17, Repz11_138 = 18;

    private static readonly int[] ExtraLBits = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
    private static readonly int[] ExtraDBits = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
    private static readonly int[] ExtraBlBits = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 7];
    private static readonly int[] BlOrder = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

    private static readonly byte[] LengthCode = new byte[MaxMatch - MinMatch + 1];
    private static readonly byte[] DistCode = new byte[512];
    private static readonly int[] BaseLength = new int[LengthCodes];
    private static readonly int[] BaseDist = new int[DCodes];
    private static readonly ushort[] StaticLLen = new ushort[LCodes + 2], StaticLCode = new ushort[LCodes + 2];
    private static readonly ushort[] StaticDLen = new ushort[DCodes], StaticDCode = new ushort[DCodes];

    /// <summary>zlib's configuration_table: good, lazy, nice, chain for levels 4..9 (index level - 4).</summary>
    private static readonly (int Good, int Lazy, int Nice, int Chain)[] Config =
        [(4, 4, 16, 16), (8, 16, 32, 32), (8, 16, 128, 128), (8, 32, 128, 256), (32, 128, 258, 1024), (32, 258, 258, 4096)];

    static Zlib()
    {
        // tr_static_init
        int length = 0, code;
        for (code = 0; code < LengthCodes - 1; code++)
        {
            BaseLength[code] = length;
            for (int n = 0; n < 1 << ExtraLBits[code]; n++) LengthCode[length++] = (byte)code;
        }

        LengthCode[length - 1] = (byte)code;
        int dist = 0;
        for (code = 0; code < 16; code++)
        {
            BaseDist[code] = dist;
            for (int n = 0; n < 1 << ExtraDBits[code]; n++) DistCode[dist++] = (byte)code;
        }

        dist >>= 7;
        for (; code < DCodes; code++)
        {
            BaseDist[code] = dist << 7;
            for (int n = 0; n < 1 << (ExtraDBits[code] - 7); n++) DistCode[256 + dist++] = (byte)code;
        }

        var blCount = new ushort[MaxBits + 1];
        int i = 0;
        while (i <= 143) { StaticLLen[i++] = 8; blCount[8]++; }
        while (i <= 255) { StaticLLen[i++] = 9; blCount[9]++; }
        while (i <= 279) { StaticLLen[i++] = 7; blCount[7]++; }
        while (i <= 287) { StaticLLen[i++] = 8; blCount[8]++; }
        GenCodes(StaticLLen, StaticLCode, LCodes + 1, blCount);
        for (int n = 0; n < DCodes; n++)
        {
            StaticDLen[n] = 5;
            StaticDCode[n] = (ushort)BiReverse(n, 5);
        }
    }

    private static int BiReverse(int code, int len)
    {
        int res = 0;
        do
        {
            res |= code & 1;
            code >>= 1;
            res <<= 1;
        } while (--len > 0);
        return res >> 1;
    }

    private static void GenCodes(ushort[] len, ushort[] codeOut, int maxCode, ushort[] blCount)
    {
        var nextCode = new ushort[MaxBits + 1];
        uint code = 0;
        for (int bits = 1; bits <= MaxBits; bits++)
        {
            code = (code + blCount[bits - 1]) << 1;
            nextCode[bits] = (ushort)code;
        }

        for (int n = 0; n <= maxCode; n++)
        {
            int l = len[n];
            if (l == 0) continue;
            codeOut[n] = (ushort)BiReverse(nextCode[l]++, l);
        }
    }

    private static int DCode(int dist) => dist < 256 ? DistCode[dist] : DistCode[256 + (dist >> 7)];

    /// <summary><c>zlib.compress(data, level)</c> (levels 4-9; Python's default level is 6 when given -1).</summary>
    public static byte[] Compress(ReadOnlySpan<byte> data, int level = 6)
    {
        if (level == -1) level = 6;
        if (level is < 4 or > 9) throw new NotSupportedException("only zlib levels 4-9 (deflate_slow) are ported");
        var s = new State(data, Config[level - 4]);
        // zlib header: CINFO 7 (32K window), CM 8; FLEVEL 2 for level 6, 3 above
        int levelFlags = level == 6 ? 2 : level < 6 ? 1 : 3;
        int header = ((8 + ((WBits - 8) << 4)) << 8) | (levelFlags << 6);
        header += 31 - header % 31;
        s.Out.Add((byte)(header >> 8));
        s.Out.Add((byte)header);
        s.DeflateSlow();
        uint adler = Adler32(data);
        s.Out.Add((byte)(adler >> 24));
        s.Out.Add((byte)(adler >> 16));
        s.Out.Add((byte)(adler >> 8));
        s.Out.Add((byte)adler);
        return [.. s.Out];
    }

    /// <summary>zlib's <c>adler32</c>.</summary>
    public static uint Adler32(ReadOnlySpan<byte> data)
    {
        uint a = 1, b = 0;
        int i = 0;
        while (i < data.Length)
        {
            int n = Math.Min(5552, data.Length - i);
            for (int k = 0; k < n; k++)
            {
                a += data[i + k];
                b += a;
            }

            i += n;
            a %= 65521;
            b %= 65521;
        }

        return (b << 16) | a;
    }

    /// <summary>A Huffman tree: zlib's <c>ct_data</c> (freq / code and dad / len) as parallel arrays.</summary>
    private sealed class Tree(int size)
    {
        public readonly int[] Freq = new int[size];
        public readonly ushort[] Code = new ushort[size];
        public readonly int[] Dad = new int[size];
        public readonly ushort[] Len = new ushort[size];
        public int MaxCode;
    }

    private sealed class State
    {
        private readonly byte[] input;
        private int nextIn;
        private readonly int goodMatch, maxLazy, niceMatch, maxChain;
        private readonly byte[] window = new byte[WindowSize];
        private readonly ushort[] prev = new ushort[WSize];
        private readonly ushort[] head = new ushort[HashSize];
        private long highWater;
        private int insH, strstart, blockStart, lookahead, insert, matchLength, prevLength, matchStart, prevMatch;
        private bool matchAvailable;
        private readonly byte[] symBuf = new byte[LitBufSize * 3];
        private int symNext;
        private readonly Tree dynL = new(HeapSize), dynD = new(2 * DCodes + 1), blTree = new(2 * BlCodes + 1);
        private readonly int[] heap = new int[2 * LCodes + 1];
        private int heapLen, heapMax;
        private readonly byte[] depth = new byte[2 * LCodes + 1];
        private readonly ushort[] blCount = new ushort[MaxBits + 1];
        private long optLen, staticLen;
        public readonly List<byte> Out = [];
        private ulong biBuf;
        private int biValid;

        public State(ReadOnlySpan<byte> data, (int Good, int Lazy, int Nice, int Chain) cfg)
        {
            input = data.ToArray();
            (goodMatch, maxLazy, niceMatch, maxChain) = cfg;
            matchLength = prevLength = MinMatch - 1;
            InitBlock();
        }

        // ------------------------------------------------------------------ bits

        private void SendBits(int value, int length)
        {
            biBuf |= (ulong)(uint)value << biValid;
            biValid += length;
            while (biValid >= 16)
            {
                Out.Add((byte)biBuf);
                Out.Add((byte)(biBuf >> 8));
                biBuf >>= 16;
                biValid -= 16;
            }
        }

        private void BiWindup()
        {
            if (biValid > 8)
            {
                Out.Add((byte)biBuf);
                Out.Add((byte)(biBuf >> 8));
            }
            else if (biValid > 0)
            {
                Out.Add((byte)biBuf);
            }

            biBuf = 0;
            biValid = 0;
        }

        // ------------------------------------------------------------------ deflate.c

        private void UpdateHash(byte c) => insH = ((insH << HashShift) ^ c) & HashMask;

        private int InsertString(int str)
        {
            UpdateHash(window[str + MinMatch - 1]);
            int matchHead = prev[str & WMask] = head[insH];
            head[insH] = (ushort)str;
            return matchHead;
        }

        private void SlideHash()
        {
            for (int n = 0; n < HashSize; n++) head[n] = (ushort)(head[n] >= WSize ? head[n] - WSize : 0);
            for (int n = 0; n < WSize; n++) prev[n] = (ushort)(prev[n] >= WSize ? prev[n] - WSize : 0);
        }

        private int ReadBuf(int at, int size)
        {
            int len = Math.Min(input.Length - nextIn, size);
            if (len == 0) return 0;
            Array.Copy(input, nextIn, window, at, len);
            nextIn += len;
            return len;
        }

        private void FillWindow()
        {
            do
            {
                int more = WindowSize - lookahead - strstart;
                if (strstart >= WSize + MaxDist)
                {
                    Array.Copy(window, WSize, window, 0, WSize - more);
                    matchStart -= WSize;
                    strstart -= WSize;
                    blockStart -= WSize;
                    if (insert > strstart) insert = strstart;
                    SlideHash();
                    more += WSize;
                }

                if (nextIn == input.Length) break;
                int n = ReadBuf(strstart + lookahead, more);
                lookahead += n;
                if (lookahead + insert >= MinMatch)
                {
                    int str = strstart - insert;
                    insH = window[str];
                    UpdateHash(window[str + 1]);
                    while (insert > 0)
                    {
                        UpdateHash(window[str + MinMatch - 1]);
                        prev[str & WMask] = head[insH];
                        head[insH] = (ushort)str;
                        str++;
                        insert--;
                        if (lookahead + insert < MinMatch) break;
                    }
                }
            } while (lookahead < MinLookahead && nextIn != input.Length);

            if (highWater < WindowSize)
            {
                long curr = strstart + (long)lookahead;
                if (highWater < curr)
                {
                    long init = Math.Min(WindowSize - curr, WinInit);
                    Array.Clear(window, (int)curr, (int)init);
                    highWater = curr + init;
                }
                else if (highWater < curr + WinInit)
                {
                    long init = Math.Min(curr + WinInit - highWater, WindowSize - highWater);
                    Array.Clear(window, (int)highWater, (int)init);
                    highWater += init;
                }
            }
        }

        private int LongestMatch(int curMatch)
        {
            int chainLength = maxChain;
            int scan = strstart;
            int bestLen = prevLength;
            int nice = niceMatch;
            int limit = strstart > MaxDist ? strstart - MaxDist : 0;
            int strend = strstart + MaxMatch;
            byte scanEnd1 = window[scan + bestLen - 1];
            byte scanEnd = window[scan + bestLen];
            if (prevLength >= goodMatch) chainLength >>= 2;
            if (nice > lookahead) nice = lookahead;
            byte[] w = window;
            do
            {
                int match = curMatch;
                if (w[match + bestLen] != scanEnd || w[match + bestLen - 1] != scanEnd1 || w[match] != w[scan] || w[match + 1] != w[scan + 1])
                    continue;
                int sc = scan + 2, m = match + 2;
                // scan[2] == match[2] by the hash; then compare up to strend (zlib's unrolled loop checks scan < strend
                // every 8 bytes, which can run past strend by at most 7 compared bytes, but its length is clamped to
                // MAX_MATCH: reproduce that exactly)
                while (true)
                {
                    bool eq = true;
                    for (int u = 0; u < 8; u++)
                    {
                        if (w[++sc] != w[++m])
                        {
                            eq = false;
                            break;
                        }
                    }

                    if (!eq || sc >= strend) break;
                }

                int len = MaxMatch - (strend - sc);
                if (len > bestLen)
                {
                    matchStart = curMatch;
                    bestLen = len;
                    if (len >= nice) break;
                    scanEnd1 = w[scan + bestLen - 1];
                    scanEnd = w[scan + bestLen];
                }
            } while ((curMatch = prev[curMatch & WMask]) > limit && --chainLength != 0);

            return bestLen <= lookahead ? bestLen : lookahead;
        }

        private bool TallyLit(byte c)
        {
            symBuf[symNext++] = 0;
            symBuf[symNext++] = 0;
            symBuf[symNext++] = c;
            dynL.Freq[c]++;
            return symNext == SymEnd;
        }

        private bool TallyDist(int distance, int length)
        {
            symBuf[symNext++] = (byte)distance;
            symBuf[symNext++] = (byte)(distance >> 8);
            symBuf[symNext++] = (byte)length;
            distance--;
            dynL.Freq[LengthCode[length] + Literals + 1]++;
            dynD.Freq[DCode(distance)]++;
            return symNext == SymEnd;
        }

        private void FlushBlock(bool last)
        {
            FlushBlockCore(blockStart >= 0 ? blockStart : -1, strstart - blockStart, last);
            blockStart = strstart;
        }

        /// <summary><c>deflate_slow</c> with <c>flush == Z_FINISH</c> and all input available.</summary>
        public void DeflateSlow()
        {
            while (true)
            {
                if (lookahead < MinLookahead)
                {
                    FillWindow();
                    if (lookahead == 0) break;
                }

                int hashHead = 0;
                if (lookahead >= MinMatch) hashHead = InsertString(strstart);
                prevLength = matchLength;
                prevMatch = matchStart;
                matchLength = MinMatch - 1;
                if (hashHead != 0 && prevLength < maxLazy && strstart - hashHead <= MaxDist)
                {
                    matchLength = LongestMatch(hashHead);
                    if (matchLength <= 5 && matchLength == MinMatch && strstart - matchStart > TooFar) matchLength = MinMatch - 1;
                }

                if (prevLength >= MinMatch && matchLength <= prevLength)
                {
                    int maxInsert = strstart + lookahead - MinMatch;
                    bool bflush = TallyDist(strstart - 1 - prevMatch, prevLength - MinMatch);
                    lookahead -= prevLength - 1;
                    prevLength -= 2;
                    do
                    {
                        if (++strstart <= maxInsert) InsertString(strstart);
                    } while (--prevLength != 0);
                    matchAvailable = false;
                    matchLength = MinMatch - 1;
                    strstart++;
                    if (bflush) FlushBlock(false);
                }
                else if (matchAvailable)
                {
                    bool bflush = TallyLit(window[strstart - 1]);
                    if (bflush) FlushBlock(false);
                    strstart++;
                    lookahead--;
                }
                else
                {
                    matchAvailable = true;
                    strstart++;
                    lookahead--;
                }
            }

            if (matchAvailable)
            {
                TallyLit(window[strstart - 1]);
                matchAvailable = false;
            }

            insert = strstart < MinMatch - 1 ? strstart : MinMatch - 1;
            FlushBlock(true);
        }

        // ------------------------------------------------------------------ trees.c

        private void InitBlock()
        {
            Array.Clear(dynL.Freq, 0, LCodes);
            Array.Clear(dynD.Freq, 0, DCodes);
            Array.Clear(blTree.Freq, 0, BlCodes);
            dynL.Freq[EndBlock] = 1;
            optLen = staticLen = 0;
            symNext = 0;
        }

        private bool Smaller(Tree t, int n, int m) => t.Freq[n] < t.Freq[m] || (t.Freq[n] == t.Freq[m] && depth[n] <= depth[m]);

        private void PqDownHeap(Tree t, int k)
        {
            int v = heap[k];
            int j = k << 1;
            while (j <= heapLen)
            {
                if (j < heapLen && Smaller(t, heap[j + 1], heap[j])) j++;
                if (Smaller(t, v, heap[j])) break;
                heap[k] = heap[j];
                k = j;
                j <<= 1;
            }

            heap[k] = v;
        }

        private void GenBitLen(Tree t, ushort[]? stree, int[] extra, int extraBase, int maxLength)
        {
            int maxCode = t.MaxCode;
            Array.Clear(blCount);
            t.Len[heap[heapMax]] = 0;
            int overflow = 0, h;
            for (h = heapMax + 1; h < HeapSize; h++)
            {
                int n = heap[h];
                int bits = t.Len[t.Dad[n]] + 1;
                if (bits > maxLength)
                {
                    bits = maxLength;
                    overflow++;
                }

                t.Len[n] = (ushort)bits;
                if (n > maxCode) continue;
                blCount[bits]++;
                int xbits = n >= extraBase ? extra[n - extraBase] : 0;
                long f = t.Freq[n];
                optLen += f * (bits + xbits);
                if (stree is not null) staticLen += f * (stree[n] + xbits);
            }

            if (overflow == 0) return;
            do
            {
                int bits = maxLength - 1;
                while (blCount[bits] == 0) bits--;
                blCount[bits]--;
                blCount[bits + 1] += 2;
                blCount[maxLength]--;
                overflow -= 2;
            } while (overflow > 0);
            for (int bits = maxLength; bits != 0; bits--)
            {
                int n = blCount[bits];
                while (n != 0)
                {
                    int m = heap[--h];
                    if (m > maxCode) continue;
                    if (t.Len[m] != bits)
                    {
                        optLen += ((long)bits - t.Len[m]) * t.Freq[m];
                        t.Len[m] = (ushort)bits;
                    }

                    n--;
                }
            }
        }

        private void BuildTree(Tree t, ushort[]? stree, int[] extra, int extraBase, int elems, int maxLength)
        {
            int maxCode = -1;
            heapLen = 0;
            heapMax = HeapSize;
            for (int n = 0; n < elems; n++)
            {
                if (t.Freq[n] != 0)
                {
                    heap[++heapLen] = maxCode = n;
                    depth[n] = 0;
                }
                else
                {
                    t.Len[n] = 0;
                }
            }

            while (heapLen < 2)
            {
                int node = heap[++heapLen] = maxCode < 2 ? ++maxCode : 0;
                t.Freq[node] = 1;
                depth[node] = 0;
                optLen--;
                if (stree is not null) staticLen -= stree[node];
            }

            t.MaxCode = maxCode;
            for (int n = heapLen / 2; n >= 1; n--) PqDownHeap(t, n);
            int next = elems;
            do
            {
                int n = heap[1];
                heap[1] = heap[heapLen--];
                PqDownHeap(t, 1);
                int m = heap[1];
                heap[--heapMax] = n;
                heap[--heapMax] = m;
                t.Freq[next] = t.Freq[n] + t.Freq[m];
                depth[next] = (byte)((depth[n] >= depth[m] ? depth[n] : depth[m]) + 1);
                t.Dad[n] = t.Dad[m] = next;
                heap[1] = next++;
                PqDownHeap(t, 1);
            } while (heapLen >= 2);
            heap[--heapMax] = heap[1];
            GenBitLen(t, stree, extra, extraBase, maxLength);
            GenCodes(t.Len, t.Code, maxCode, blCount);
        }

        private void ScanTree(Tree t, int maxCode)
        {
            int prevlen = -1, nextlen = t.Len[0], count = 0, maxCount = 7, minCount = 4;
            if (nextlen == 0)
            {
                maxCount = 138;
                minCount = 3;
            }

            t.Len[maxCode + 1] = 0xffff;
            for (int n = 0; n <= maxCode; n++)
            {
                int curlen = nextlen;
                nextlen = t.Len[n + 1];
                if (++count < maxCount && curlen == nextlen) continue;
                if (count < minCount) blTree.Freq[curlen] += count;
                else if (curlen != 0)
                {
                    if (curlen != prevlen) blTree.Freq[curlen]++;
                    blTree.Freq[Rep3_6]++;
                }
                else if (count <= 10) blTree.Freq[Repz3_10]++;
                else blTree.Freq[Repz11_138]++;
                count = 0;
                prevlen = curlen;
                if (nextlen == 0) (maxCount, minCount) = (138, 3);
                else if (curlen == nextlen) (maxCount, minCount) = (6, 3);
                else (maxCount, minCount) = (7, 4);
            }
        }

        private void SendCode(int c, Tree t) => SendBits(t.Code[c], t.Len[c]);

        private void SendTree(Tree t, int maxCode)
        {
            int prevlen = -1, nextlen = t.Len[0], count = 0, maxCount = 7, minCount = 4;
            if (nextlen == 0)
            {
                maxCount = 138;
                minCount = 3;
            }

            for (int n = 0; n <= maxCode; n++)
            {
                int curlen = nextlen;
                nextlen = t.Len[n + 1];
                if (++count < maxCount && curlen == nextlen) continue;
                if (count < minCount)
                {
                    do SendCode(curlen, blTree); while (--count != 0);
                }
                else if (curlen != 0)
                {
                    if (curlen != prevlen)
                    {
                        SendCode(curlen, blTree);
                        count--;
                    }

                    SendCode(Rep3_6, blTree);
                    SendBits(count - 3, 2);
                }
                else if (count <= 10)
                {
                    SendCode(Repz3_10, blTree);
                    SendBits(count - 3, 3);
                }
                else
                {
                    SendCode(Repz11_138, blTree);
                    SendBits(count - 11, 7);
                }

                count = 0;
                prevlen = curlen;
                if (nextlen == 0) (maxCount, minCount) = (138, 3);
                else if (curlen == nextlen) (maxCount, minCount) = (6, 3);
                else (maxCount, minCount) = (7, 4);
            }
        }

        private int BuildBlTree()
        {
            ScanTree(dynL, dynL.MaxCode);
            ScanTree(dynD, dynD.MaxCode);
            BuildTree(blTree, null, ExtraBlBits, 0, BlCodes, MaxBlBits);
            int maxBlIndex;
            for (maxBlIndex = BlCodes - 1; maxBlIndex >= 3; maxBlIndex--)
                if (blTree.Len[BlOrder[maxBlIndex]] != 0) break;
            optLen += 3 * ((long)maxBlIndex + 1) + 5 + 5 + 4;
            return maxBlIndex;
        }

        private void SendAllTrees(int lcodes, int dcodes, int blcodes)
        {
            SendBits(lcodes - 257, 5);
            SendBits(dcodes - 1, 5);
            SendBits(blcodes - 4, 4);
            for (int rank = 0; rank < blcodes; rank++) SendBits(blTree.Len[BlOrder[rank]], 3);
            SendTree(dynL, lcodes - 1);
            SendTree(dynD, dcodes - 1);
        }

        private void CompressBlock(ushort[] lcode, ushort[] llen, ushort[] dcode, ushort[] dlen)
        {
            int sx = 0;
            while (sx < symNext)
            {
                int dist = symBuf[sx++];
                dist += symBuf[sx++] << 8;
                int lc = symBuf[sx++];
                if (dist == 0)
                {
                    SendBits(lcode[lc], llen[lc]);
                }
                else
                {
                    int code = LengthCode[lc];
                    SendBits(lcode[code + Literals + 1], llen[code + Literals + 1]);
                    int extra = ExtraLBits[code];
                    if (extra != 0) SendBits(lc - BaseLength[code], extra);
                    dist--;
                    code = DCode(dist);
                    SendBits(dcode[code], dlen[code]);
                    extra = ExtraDBits[code];
                    if (extra != 0) SendBits(dist - BaseDist[code], extra);
                }
            }

            SendBits(lcode[EndBlock], llen[EndBlock]);
        }

        /// <summary><c>_tr_flush_block</c>; <paramref name="buf"/> is the block's start in the window, or -1 (NULL).</summary>
        private void FlushBlockCore(int buf, int storedLen, bool last)
        {
            BuildTree(dynL, StaticLLen, ExtraLBits, Literals + 1, LCodes, MaxBits);
            BuildTree(dynD, StaticDLen, ExtraDBits, 0, DCodes, MaxBits);
            int maxBlIndex = BuildBlTree();
            long optLenB = (optLen + 3 + 7) >> 3;
            long staticLenB = (staticLen + 3 + 7) >> 3;
            if (staticLenB <= optLenB) optLenB = staticLenB;
            if (storedLen + 4 <= optLenB && buf != -1)
            {
                SendBits(last ? 1 : 0, 3);   // STORED_BLOCK << 1
                BiWindup();
                Out.Add((byte)storedLen);
                Out.Add((byte)(storedLen >> 8));
                Out.Add((byte)~storedLen);
                Out.Add((byte)(~storedLen >> 8));
                for (int i = 0; i < storedLen; i++) Out.Add(window[buf + i]);
            }
            else if (staticLenB == optLenB)
            {
                SendBits((1 << 1) + (last ? 1 : 0), 3);
                CompressBlock(StaticLCode, StaticLLen, StaticDCode, StaticDLen);
            }
            else
            {
                SendBits((2 << 1) + (last ? 1 : 0), 3);
                SendAllTrees(dynL.MaxCode + 1, dynD.MaxCode + 1, maxBlIndex + 1);
                CompressBlock(dynL.Code, dynL.Len, dynD.Code, dynD.Len);
            }

            InitBlock();
            if (last) BiWindup();
        }
    }
}
