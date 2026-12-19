namespace NanoOcr;

/// <summary>
/// NumPy's float32 <c>np.exp</c> as its SIMD loop computes it on x86-64 with AVX2 / AVX-512
/// (<c>loops_exponent_log.dispatch.c.src: simd_exp_FLOAT</c>): rint(x·log2 e) by the 1.5·2^23 trick, Cody-Waite range
/// reduction, a 5/2-degree rational minimax polynomial in fused multiply-adds, then a scale by 2^k. It is not glibc's
/// <c>expf</c> (they differ in the last bit on about 40% of inputs), and it decides the formula detector's scores bit
/// for bit. Checked against <c>np.exp</c> on 200,000 random float32 values with no difference.
/// </summary>
internal static class NpExp
{
    private const float CodyWaiteHigh = -6.93145752e-1f, CodyWaiteLow = -1.42860677e-6f;
    private const float P0 = 9.999999999980870924916e-01f, P1 = 7.257664613233124478488e-01f, P2 = 2.473615434895520810817e-01f,
        P3 = 5.114512081637298353406e-02f, P4 = 6.757896990527504603057e-03f, P5 = 5.082762527590693718096e-04f;
    private const float Q0 = 1.0f, Q1 = -2.742335390411667452936e-01f, Q2 = 2.159509375685829852307e-02f;
    private const float CvtMagic = 12582912f;   // 0x1.8p23
    private const float Log2E = 1.442695040888963407359924681001892137f;
    private const float XMax = 88.72283935546875f, XMin = -103.97208404541015625f;

    /// <summary><c>np.exp</c> of one float32.</summary>
    public static float Exp(float x)
    {
        if (float.IsNaN(x)) return x;
        if (x >= XMax) return float.PositiveInfinity;
        if (x <= XMin) return 0f;
        float q = x * Log2E;
        q = q + CvtMagic - CvtMagic;
        float r = MathF.FusedMultiplyAdd(q, CodyWaiteHigh, x);
        r = MathF.FusedMultiplyAdd(q, CodyWaiteLow, r);
        float num = MathF.FusedMultiplyAdd(P5, r, P4);
        num = MathF.FusedMultiplyAdd(num, r, P3);
        num = MathF.FusedMultiplyAdd(num, r, P2);
        num = MathF.FusedMultiplyAdd(num, r, P1);
        num = MathF.FusedMultiplyAdd(num, r, P0);
        float den = MathF.FusedMultiplyAdd(Q2, r, Q1);
        den = MathF.FusedMultiplyAdd(den, r, Q0);
        float p = num / den;
        return (float)System.Math.ScaleB((double)p, (int)q);   // vscalefps: one rounding
    }
}
