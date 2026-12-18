namespace MynaOcr;

/// <summary>CPython's float functions where .NET's differ in the last bit or in sign conventions.</summary>
internal static class PyMathFn
{
    /// <summary>
    /// CPython 3.13 <c>math.hypot(x, y)</c>: <c>vector_norm</c> (lossless scaling, exact squares, a differential
    /// correction), which can differ from <c>sqrt(x*x + y*y)</c> and from libm's hypot in the last bit.
    /// </summary>
    public static double Hypot(double x, double y)
    {
        x = Math.Abs(x);
        y = Math.Abs(y);
        bool nan = double.IsNaN(x) || double.IsNaN(y);
        double max = 0.0;
        if (x > max) max = x;
        if (y > max) max = y;
        return VectorNorm(x, y, max, nan);
    }

    private static double VectorNorm(double x0, double x1, double max, bool foundNan)
    {
        if (double.IsInfinity(max)) return max;
        if (foundNan) return double.NaN;
        if (max == 0.0) return max;
        int maxE = Frexp(max);
        if (maxE < -1023)
        {
            // subnormals: convert to normals
            const double dblMin = 2.2250738585072014e-308;
            return dblMin * VectorNorm(x0 / dblMin, x1 / dblMin, max / dblMin, foundNan);
        }

        double scale = Math.ScaleB(1.0, -maxE);
        double csum = 1.0, frac1 = 0.0, frac2 = 0.0;
        foreach (double v in (ReadOnlySpan<double>)[x0, x1])
        {
            double x = v * scale;                         // lossless scaling
            (double prHi, double prLo) = DlMul(x, x);    // lossless squaring
            (double smHi, double smLo) = DlFastSum(csum, prHi);
            csum = smHi;
            frac1 += prLo;
            frac2 += smLo;
        }

        double h = Math.Sqrt(csum - 1.0 + (frac1 + frac2));
        {
            (double prHi, double prLo) = DlMul(-h, h);
            (double smHi, double smLo) = DlFastSum(csum, prHi);
            csum = smHi;
            frac1 += prLo;
            frac2 += smLo;
        }

        double xx = csum - 1.0 + (frac1 + frac2);
        h += xx / (2.0 * h);
        return h / scale;
    }

    private static (double, double) DlMul(double x, double y)
    {
        double z = x * y;
        return (z, Math.FusedMultiplyAdd(x, y, -z));
    }

    private static (double, double) DlFastSum(double a, double b)
    {
        double x = a + b;
        double z = x - a;
        return (x, b - z);
    }

    // frexp's exponent: max = m * 2^e with 0.5 <= m < 1
    private static int Frexp(double v)
    {
        long bits = BitConverter.DoubleToInt64Bits(v);
        int exp = (int)((bits >> 52) & 0x7FF);
        if (exp == 0)
        {
            // subnormal
            int lz = System.Numerics.BitOperations.LeadingZeroCount((ulong)(bits & 0xFFFFFFFFFFFFFL)) - 12;
            return -1022 - lz;
        }

        return exp - 1022;
    }

    /// <summary>Python's float <c>a % b</c> (the result takes the divisor's sign; CPython's <c>float_rem</c>).</summary>
    public static double Mod(double a, double b)
    {
        double mod = a % b;   // C fmod
        if (mod != 0.0)
        {
            if ((b < 0) != (mod < 0)) mod += b;
        }
        else
        {
            mod = Math.CopySign(0.0, b);
        }

        return mod;
    }

    /// <summary>Python's <c>math.degrees</c>: <c>x * (180 / pi)</c>.</summary>
    public static double Degrees(double x) => x * (180.0 / Math.PI);

    /// <summary>Python's int floor division <c>a // b</c>.</summary>
    public static int FloorDiv(int a, int b) => (int)Math.Floor((double)a / b);

    /// <summary>Python's int <c>a % b</c> (non-negative for a positive divisor).</summary>
    public static int IntMod(int a, int b)
    {
        int m = a % b;
        return m != 0 && (m < 0) != (b < 0) ? m + b : m;
    }
}
