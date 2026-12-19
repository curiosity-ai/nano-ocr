using System.Numerics;

namespace NanoOcr;

/// <summary>
/// numpy behaviours the detection stages depend on to the last bit (numpy 2.5 on x86-64 with AVX-512, as the
/// reference runs): the float32 <c>np.exp</c> kernel, <c>np.interp</c>'s search, <c>np.arange</c>'s fill, and
/// <c>np.random.default_rng(0).choice(n, k, replace=False)</c>.
/// </summary>
internal static class NpDet
{
    /// <summary>
    /// numpy's float32 <c>exp</c> (<c>simd_exp_FLOAT</c>, loops_exponent_log.dispatch.c.src — used for every float32
    /// element, strided or not): Cody-Waite reduction by <c>round(x·log2 e)</c>, a 5th/2nd-order rational Remez
    /// approximation with fused multiply-adds, scaled by <c>2^k</c>. Up to 2.5 ULP from the true value, so not
    /// <see cref="MathF.Exp"/>.
    /// </summary>
    public static float ExpF(float x)
    {
        const float XMax = 88.72283935546875f, XMin = -103.97208404541015625f;
        if (float.IsNaN(x)) return float.NaN;
        if (x >= XMax) return float.PositiveInfinity;
        if (x <= XMin) return 0f;
        const float Log2E = 1.442695040888963407359924681001892137f;
        const float Magic = 12582912f;        // 0x1.8p23
        const float C1 = -6.93145752e-1f, C2 = -1.42860677e-6f;
        const float P0 = 9.999999999980870924916e-01f, P1 = 7.257664613233124478488e-01f, P2 = 2.473615434895520810817e-01f,
            P3 = 5.114512081637298353406e-02f, P4 = 6.757896990527504603057e-03f, P5 = 5.082762527590693718096e-04f;
        const float Q0 = 1.0f, Q1 = -2.742335390411667452936e-01f, Q2 = 2.159509375685829852307e-02f;
        float q = x * Log2E;
        q = q + Magic;
        q = q - Magic;
        float r = MathF.FusedMultiplyAdd(q, C1, x);
        r = MathF.FusedMultiplyAdd(q, C2, r);
        r = MathF.FusedMultiplyAdd(q, 0f, r);
        float num = MathF.FusedMultiplyAdd(P5, r, P4);
        num = MathF.FusedMultiplyAdd(num, r, P3);
        num = MathF.FusedMultiplyAdd(num, r, P2);
        num = MathF.FusedMultiplyAdd(num, r, P1);
        num = MathF.FusedMultiplyAdd(num, r, P0);
        float den = MathF.FusedMultiplyAdd(Q2, r, Q1);
        den = MathF.FusedMultiplyAdd(den, r, Q0);
        float poly = num / den;
        return ScaleF(poly, (int)q);
    }

    /// <summary><c>_mm512_scalef_ps(v, k)</c> for an integral k: <c>v·2^k</c>, rounded once.</summary>
    private static float ScaleF(float v, int k)
    {
        double r = v * Math.Pow(2.0, k); // exact in double for the exponents reachable here; one rounding to float
        return (float)r;
    }

    /// <summary>
    /// <c>np.interp(x, xp, fp)</c> for one point (float64 arithmetic; xp, fp already widened): numpy's
    /// <c>binary_search_with_guess</c> (which, for an xp that is not increasing, decides which segment is used) and
    /// its interpolation rule. <paramref name="guess"/> carries the previous index as numpy's loop does.
    /// </summary>
    public static double Interp(double x, ReadOnlySpan<double> xp, ReadOnlySpan<double> fp, ref int guess, ReadOnlySpan<double> slopes)
    {
        int len = xp.Length;
        if (double.IsNaN(x)) return x;
        if (len == 1) return fp[0];
        int j = BinarySearchWithGuess(x, xp, guess);
        guess = j;
        if (j == -1) return fp[0];
        if (j == len) return fp[len - 1];
        if (j == len - 1) return fp[j];
        if (xp[j] == x) return fp[j];
        double slope = slopes.IsEmpty ? (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]) : slopes[j];
        double r = (slope * (x - xp[j])) + fp[j];
        if (double.IsNaN(r))
        {
            r = (slope * (x - xp[j + 1])) + fp[j + 1];
            if (double.IsNaN(r) && fp[j] == fp[j + 1]) r = fp[j];
        }

        return r;
    }

    /// <summary><c>np.interp</c> over many points (the slopes precomputed when there are no more of them than points, as numpy does).</summary>
    public static double[] Interp(ReadOnlySpan<double> x, ReadOnlySpan<double> xp, ReadOnlySpan<double> fp)
    {
        var res = new double[x.Length];
        double[] slopes = [];
        if (xp.Length > 1 && xp.Length <= x.Length)
        {
            slopes = new double[xp.Length - 1];
            for (int i = 0; i < slopes.Length; i++) slopes[i] = (fp[i + 1] - fp[i]) / (xp[i + 1] - xp[i]);
        }

        int g = 0;
        for (int i = 0; i < x.Length; i++) res[i] = Interp(x[i], xp, fp, ref g, slopes);
        return res;
    }

    private static int BinarySearchWithGuess(double key, ReadOnlySpan<double> arr, int guess)
    {
        const int LikelyInCacheSize = 8;
        int len = arr.Length;
        int imin = 0, imax = len;
        if (key > arr[len - 1]) return len;
        if (key < arr[0]) return -1;
        if (len <= 4)
        {
            int i = 1;
            for (; i < len && key >= arr[i]; i++)
            {
            }

            return i - 1;
        }

        if (guess > len - 3) guess = len - 3;
        if (guess < 1) guess = 1;
        if (key < arr[guess])
        {
            if (key < arr[guess - 1])
            {
                imax = guess - 1;
                if (guess > LikelyInCacheSize && key >= arr[guess - LikelyInCacheSize]) imin = guess - LikelyInCacheSize;
            }
            else
            {
                return guess - 1;
            }
        }
        else
        {
            if (key < arr[guess + 1]) return guess;
            if (key < arr[guess + 2]) return guess + 1;
            imin = guess + 2;
            if (guess < len - LikelyInCacheSize - 1 && key < arr[guess + LikelyInCacheSize]) imax = guess + LikelyInCacheSize;
        }

        while (imin < imax)
        {
            int imid = imin + ((imax - imin) >> 1);
            if (key >= arr[imid]) imin = imid + 1;
            else imax = imid;
        }

        return imin - 1;
    }

    /// <summary>
    /// <c>np.arange(start, stop, step)</c> in float64: length <c>ceil((stop − start) / step)</c>, element i
    /// <c>start + i·d</c> with <c>d = (start + step) − start</c> (numpy's fill).
    /// </summary>
    public static double[] Arange(double start, double stop, double step)
    {
        double len = Math.Ceiling((stop - start) / step);
        int n = len > 0 ? (int)len : 0;
        var r = new double[n];
        if (n == 0) return r;
        r[0] = start;
        if (n == 1) return r;
        double second = start + step;
        double d = second - start;
        r[1] = second;
        for (int i = 2; i < n; i++) r[i] = start + (i * d);
        return r;
    }

    /// <summary>Python's <c>round(x)</c> to an int (half to even).</summary>
    public static long Round(double x) => (long)Math.Round(x, MidpointRounding.ToEven);

    /// <summary>
    /// The set (in numpy's order before its final shuffle) of <c>np.random.default_rng(0).choice(n, k, replace=False)</c>
    /// for <c>n &gt; 10000</c> and <c>k &gt; n / 50</c>: numpy's tail shuffle (<c>_shuffle_int</c>) driven by PCG64
    /// seeded from <c>SeedSequence(0)</c>, bounded draws by Lemire's method on the 32-bit stream.
    /// </summary>
    public static long[] ChoiceSeed0(long n, long k)
    {
        if (!(n > 10000 && k > n / 50))
        {
            throw new NotSupportedException("Floyd's branch of Generator.choice is not ported");
        }

        var rng = new Pcg64(0xdb2cd7e7b0f478beUL, 0xabf4641a2c71ba49UL, 0x20c6ed6d9d7b8d41UL, 0x2c4099de223c39d4UL);
        var idx = new long[n];
        for (long i = 0; i < n; i++) idx[i] = i;
        long first = Math.Max(n - k, 1);
        for (long i = n - 1; i >= first; i--)
        {
            long j = (long)rng.BoundedUInt64((ulong)i);
            (idx[i], idx[j]) = (idx[j], idx[i]);
        }

        return idx[(int)(n - k)..];
    }

    /// <summary>numpy's PCG64 (XSL-RR 128/64) with its buffered 32-bit stream.</summary>
    private sealed class Pcg64
    {
        private static readonly UInt128 Mult = new(2549297995355413924UL, 4865540595714422341UL);
        private UInt128 _state;
        private readonly UInt128 _inc;
        private bool _hasUInt32;
        private uint _uinteger;

        public Pcg64(ulong seedHigh, ulong seedLow, ulong incHigh, ulong incLow)
        {
            var initstate = new UInt128(seedHigh, seedLow);
            var initseq = new UInt128(incHigh, incLow);
            _state = 0;
            _inc = (initseq << 1) | 1;
            Step();
            _state += initstate;
            Step();
        }

        private void Step() => _state = unchecked((_state * Mult) + _inc);

        private ulong Next64()
        {
            Step();
            ulong hi = (ulong)(_state >> 64), lo = (ulong)_state;
            return BitOperations.RotateRight(hi ^ lo, (int)(_state >> 122));
        }

        private uint Next32()
        {
            if (_hasUInt32)
            {
                _hasUInt32 = false;
                return _uinteger;
            }

            ulong next = Next64();
            _hasUInt32 = true;
            _uinteger = (uint)(next >> 32);
            return (uint)next;
        }

        /// <summary><c>random_bounded_uint64(bitgen, 0, rng, 0, false)</c> for <c>rng</c> below 2^32.</summary>
        public ulong BoundedUInt64(ulong rng)
        {
            if (rng == 0) return 0;
            if (rng > 0xFFFFFFFFUL) throw new NotSupportedException("64-bit bounded draws are not ported");
            if (rng == 0xFFFFFFFFUL) return Next32();
            uint rngExcl = (uint)rng + 1;
            ulong m = (ulong)Next32() * rngExcl;
            uint leftover = (uint)m;
            if (leftover < rngExcl)
            {
                uint threshold = (uint.MaxValue - (uint)rng) % rngExcl;
                while (leftover < threshold)
                {
                    m = (ulong)Next32() * rngExcl;
                    leftover = (uint)m;
                }
            }

            return m >> 32;
        }
    }
}
