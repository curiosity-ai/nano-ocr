namespace MynaOcr;

/// <summary>
/// Python's <c>math</c> functions the recognition passes use, with the results CPython gives on Linux (glibc). .NET's
/// <see cref="Math.Exp"/> and <see cref="Math.Log(double)"/> call the C library on Linux, so they agree with
/// <c>math.exp</c> / <c>math.log</c> there; .NET has no <c>log1p</c> (<c>double.LogP1</c> is <c>log(1 + x)</c>), so
/// glibc's is ported here.
/// </summary>
internal static class PyMath
{
    private const double Ln2Hi = 6.93147180369123816490e-01;
    private const double Ln2Lo = 1.90821492927058770002e-10;
    private const double Lp1 = 6.666666666666735130e-01;
    private const double Lp2 = 3.999999999940941908e-01;
    private const double Lp3 = 2.857142874366239149e-01;
    private const double Lp4 = 2.222219843214978396e-01;
    private const double Lp5 = 1.818357216161805012e-01;
    private const double Lp6 = 1.531383769920937332e-01;
    private const double Lp7 = 1.479819860511658591e-01;

    private static int High(double x) => (int)(BitConverter.DoubleToInt64Bits(x) >> 32);

    private static double WithHigh(double x, int hi) =>
        BitConverter.Int64BitsToDouble(((long)hi << 32) | (BitConverter.DoubleToInt64Bits(x) & 0xFFFFFFFFL));

    private static double Fma(double a, double b, double c) => Math.FusedMultiplyAdd(a, b, c);

    /// <summary>
    /// <c>math.log1p</c>: glibc's <c>sysdeps/ieee754/dbl-64/s_log1p.c</c> as its x86-64 FMA build (<c>__log1p_fma</c>,
    /// the variant glibc selects on any CPU with FMA) evaluates it: the operations transcribed from that build's
    /// machine code (glibc 2.39), fused where it fuses them. Pinned against Python's <c>math.log1p</c> on 450,000
    /// arguments (<c>Log1pMatchesGlibc</c>).
    /// </summary>
    public static double Log1p(double x)
    {
        double f = 0, c = 0, u;
        int hx = High(x), ax = hx & 0x7fffffff, k = 1, hu = 0;
        if (hx < 0x3FDA827A)
        {
            if (ax >= 0x3ff00000)
                return x == -1.0 ? double.NegativeInfinity : double.NaN;
            if (ax < 0x3e200000)
                return ax < 0x3c900000 ? x : Fma(-(x * x), 0.5, x);
            if (hx > 0 || hx <= unchecked((int)0xbfd2bec3))
            {
                k = 0;
                f = x;
                hu = 1;
            }
        }
        else if (hx >= 0x7ff00000)
        {
            return x + x;
        }

        if (k != 0)
        {
            if (hx < 0x43400000)
            {
                u = 1.0 + x;
                hu = High(u);
                k = (hu >> 20) - 1023;
                c = k > 0 ? 1.0 - (u - x) : x - (u - 1.0);
                c /= u;
            }
            else
            {
                u = x;
                hu = High(u);
                k = (hu >> 20) - 1023;
                c = 0;
            }

            hu &= 0x000fffff;
            if (hu < 0x6a09e)
            {
                u = WithHigh(u, hu | 0x3ff00000);
            }
            else
            {
                k += 1;
                u = WithHigh(u, hu | 0x3fe00000);
                hu = (0x00100000 - hu) >> 2;
            }

            f = u - 1.0;
        }

        double hfsq = 0.5 * f * f;
        if (hu == 0)
        {
            if (f == 0)
                return k == 0 ? 0 : Fma(k, Ln2Hi, Fma(k, Ln2Lo, c));
            double r0 = Fma(-f, 0.6666666666666666, 1.0) * hfsq;
            return k == 0 ? f - r0 : Fma(k, Ln2Hi, -((r0 - Fma(k, Ln2Lo, c)) - f));
        }

        double s = f / (2.0 + f);
        double z = s * s;
        double r2 = Fma(z, Lp3, Lp2), r3 = Fma(z, Lp5, Lp4), r4 = Fma(z, Lp7, Lp6);
        double z2 = z * z, z4 = z2 * z2, z6 = z2 * z4;
        double r = Fma(z6, r4, Fma(z4, r3, Fma(z, Lp1, z2 * r2)));
        double sr = (r + hfsq) * s;
        return k == 0 ? f - (hfsq - sr) : Fma(k, Ln2Hi, -((hfsq - (Fma(k, Ln2Lo, c) + sr)) - f));
    }
}
