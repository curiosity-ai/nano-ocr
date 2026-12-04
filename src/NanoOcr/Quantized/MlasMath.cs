using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NanoOcr.Quantized;

/// <summary>
/// ONNX Runtime's float <c>Tanh</c> and <c>Gelu(approximate="tanh")</c> as its CPU provider computes
/// them: MLAS's rational approximation of tanh (<c>MlasComputeTanh</c>: the input clamped to ±9, an
/// odd degree-13 numerator over an even degree-6 denominator, both by Horner's rule in fused
/// multiply-adds, then one division), and Gelu as <c>0.5·x·(1 + tanh(x·(c·b·x² + b)))</c> with
/// <c>b = √(2/π)</c>, <c>c = 0.044715</c>, unfused. Measured against ORT 1.29 on 2.4 million inputs in
/// [−12, 12]: every value identical (the exact tanh differs on half of them by an ulp or two).
/// </summary>
internal static class MlasMath
{
    private const float Lower = -9f, Upper = 9f;
    private const float A13 = -2.76076847742355e-16f, A11 = 2.00018790482477e-13f, A9 = -8.60467152213735e-11f;
    private const float A7 = 5.12229709037114e-08f, A5 = 1.48572235717979e-05f, A3 = 6.37261928875436e-04f, A1 = 4.89352455891786e-03f;
    private const float B6 = 1.19825839466702e-06f, B4 = 1.18534705686654e-04f, B2 = 2.26843463243900e-03f, B0 = 4.89352518554385e-03f;

    internal static readonly float GeluB = (float)Math.Sqrt(2 / Math.PI);
    internal static readonly float GeluCB = 0.044715f * GeluB;

    /// <summary>One value of MLAS's tanh.</summary>
    public static float Tanh(float x)
    {
        x = Math.Clamp(x, Lower, Upper);
        float x2 = x * x;
        float p = MathF.FusedMultiplyAdd(x2, A13, A11);
        p = MathF.FusedMultiplyAdd(p, x2, A9);
        p = MathF.FusedMultiplyAdd(p, x2, A7);
        p = MathF.FusedMultiplyAdd(p, x2, A5);
        p = MathF.FusedMultiplyAdd(p, x2, A3);
        p = MathF.FusedMultiplyAdd(p, x2, A1);
        p *= x;
        float q = MathF.FusedMultiplyAdd(x2, B6, B4);
        q = MathF.FusedMultiplyAdd(q, x2, B2);
        q = MathF.FusedMultiplyAdd(q, x2, B0);
        return p / q;
    }

    /// <summary>One value of ORT's tanh-approximated Gelu.</summary>
    public static float Gelu(float x) => 0.5f * x * (Tanh(x * ((GeluCB * x * x) + GeluB)) + 1f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Tanh(Vector256<float> x)
    {
        x = Vector256.Min(Vector256.Max(x, Vector256.Create(Lower)), Vector256.Create(Upper));
        Vector256<float> x2 = x * x;
        Vector256<float> p = Vector256.FusedMultiplyAdd(x2, Vector256.Create(A13), Vector256.Create(A11));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create(A9));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create(A7));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create(A5));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create(A3));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create(A1));
        p *= x;
        Vector256<float> q = Vector256.FusedMultiplyAdd(x2, Vector256.Create(B6), Vector256.Create(B4));
        q = Vector256.FusedMultiplyAdd(q, x2, Vector256.Create(B2));
        q = Vector256.FusedMultiplyAdd(q, x2, Vector256.Create(B0));
        return p / q;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Gelu(Vector256<float> x)
    {
        Vector256<float> u = x * ((Vector256.Create(GeluCB) * x * x) + Vector256.Create(GeluB));
        return Vector256.Create(0.5f) * x * (Tanh(u) + Vector256<float>.One);
    }

    /// <summary>Gelu of every value of <paramref name="src"/> into <paramref name="dst"/>.</summary>
    public static void Gelu(ReadOnlySpan<float> src, Span<float> dst)
    {
        int i = 0, n = src.Length;
        if (Fma.IsSupported)
        {
            ref float s = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src);
            ref float d = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dst);
            for (; i <= n - 8; i += 8)
            {
                Gelu(Vector256.LoadUnsafe(ref s, (nuint)i)).StoreUnsafe(ref d, (nuint)i);
            }
        }

        for (; i < n; i++)
        {
            dst[i] = Gelu(src[i]);
        }
    }
}
