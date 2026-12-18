namespace MynaOcr.Core;

/// <summary>Port of fastnp.py: <c>np.median</c> of a 1-D array, same value and type.</summary>
public static class FastNp
{
    /// <summary><c>np.median</c> of float32 values: float32 result (middle value, or float32 mean of the two middle).</summary>
    public static float Median(ReadOnlySpan<float> a)
    {
        if (a.Length == 0) return float.NaN;
        float[] s = a.ToArray();
        Array.Sort(s);
        if (float.IsNaN(s[^1]) || float.IsNaN(s[0])) return float.NaN;
        int n = s.Length;
        // fastnp: t(t(t(0) + lo) + hi) / t(2)
        return n % 2 == 1 ? s[n / 2] : (0f + s[n / 2 - 1] + s[n / 2]) / 2f;
    }

    /// <summary><c>np.median</c> of float64 values.</summary>
    public static double Median(ReadOnlySpan<double> a)
    {
        if (a.Length == 0) return double.NaN;
        double[] s = a.ToArray();
        Array.Sort(s);
        if (double.IsNaN(s[^1]) || double.IsNaN(s[0])) return double.NaN;
        int n = s.Length;
        return n % 2 == 1 ? s[n / 2] : (0.0 + s[n / 2 - 1] + s[n / 2]) / 2.0;
    }

    /// <summary><c>np.median</c> of integers: a float64 result.</summary>
    public static double Median(ReadOnlySpan<long> a)
    {
        if (a.Length == 0) return double.NaN;
        long[] s = a.ToArray();
        Array.Sort(s);
        int n = s.Length;
        return n % 2 == 1 ? s[n / 2] : (0.0 + s[n / 2 - 1] + (double)s[n / 2]) / 2.0;
    }

    /// <summary><c>np.median</c> of integers: a float64 result.</summary>
    public static double Median(ReadOnlySpan<int> a)
    {
        long[] l = new long[a.Length];
        for (int i = 0; i < a.Length; i++) l[i] = a[i];
        return Median(l);
    }
}
