using System.Globalization;
using System.Numerics;
using System.Text;

namespace NanoOcr;

/// <summary>
/// A JSON object whose keys keep their insertion order, as a Python dict does (what <see cref="PyJson.Dumps"/> writes).
/// Values: <c>null</c>, <c>bool</c>, <c>int</c> / <c>long</c>, <c>double</c>, <c>string</c>, <see cref="PyDict"/> or a
/// list of values (<c>IEnumerable&lt;object?&gt;</c> other than a string).
/// </summary>
public sealed class PyDict : List<KeyValuePair<string, object?>>
{
    public void Add(string key, object? value) => Add(new KeyValuePair<string, object?>(key, value));

    public object? this[string key]
    {
        get
        {
            foreach (var kv in this)
                if (kv.Key == key) return kv.Value;
            throw new KeyNotFoundException(key);
        }
    }
}

/// <summary>
/// Python's <c>json.dumps</c> as cli.py calls it (<c>ensure_ascii=False, indent=1</c>), and Python's float formatting:
/// <c>repr(float)</c> and <c>format(x, ".nf")</c>.
/// </summary>
public static class PyJson
{
    /// <summary>
    /// <c>json.dumps(obj, ensure_ascii=False, indent=indent)</c>: with an indent, items are separated by "," and a newline,
    /// keys by ": "; empty containers are "[]" / "{}"; floats are written as <c>float.__repr__</c> (NaN / Infinity as
    /// Python writes them); strings escape only '"', '\\' and control characters.
    /// </summary>
    public static string Dumps(object? obj, int? indent = 1)
    {
        var sb = new StringBuilder();
        Write(sb, obj, indent, 0);
        return sb.ToString();
    }

    private static void Newline(StringBuilder sb, int? indent, int level)
    {
        if (indent is not int n) return;
        sb.Append('\n');
        sb.Append(' ', n * level);
    }

    private static void Write(StringBuilder sb, object? v, int? indent, int level)
    {
        switch (v)
        {
            case null:
                sb.Append("null");
                break;
            case bool b:
                sb.Append(b ? "true" : "false");
                break;
            case string s:
                WriteString(sb, s);
                break;
            case int i:
                sb.Append(i.ToString(CultureInfo.InvariantCulture));
                break;
            case long l:
                sb.Append(l.ToString(CultureInfo.InvariantCulture));
                break;
            case double d:
                sb.Append(double.IsNaN(d) ? "NaN" : double.IsPositiveInfinity(d) ? "Infinity" : double.IsNegativeInfinity(d) ? "-Infinity" : Repr(d));
                break;
            case float f:
                throw new ArgumentException($"float32 value {f}: convert to double where Python calls float()");
            case PyDict dict:
                if (dict.Count == 0)
                {
                    sb.Append("{}");
                    break;
                }

                sb.Append('{');
                for (int k = 0; k < dict.Count; k++)
                {
                    if (k > 0) sb.Append(indent is null ? ", " : ",");
                    Newline(sb, indent, level + 1);
                    WriteString(sb, dict[k].Key);
                    sb.Append(": ");
                    Write(sb, dict[k].Value, indent, level + 1);
                }

                Newline(sb, indent, level);
                sb.Append('}');
                break;
            case System.Collections.IEnumerable list:
                int count = 0;
                foreach (object? item in list)
                {
                    sb.Append(count++ == 0 ? "[" : indent is null ? ", " : ",");
                    Newline(sb, indent, level + 1);
                    Write(sb, item, indent, level + 1);
                }

                if (count == 0)
                {
                    sb.Append("[]");
                    break;
                }

                Newline(sb, indent, level);
                sb.Append(']');
                break;
            default:
                throw new ArgumentException($"not JSON serialisable: {v.GetType()}");
        }
    }

    /// <summary><c>json.encoder.py_encode_basestring</c> (ensure_ascii=False).</summary>
    private static void WriteString(StringBuilder sb, string s)
    {
        sb.Append('"');
        foreach (char c in s)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                case '\b': sb.Append("\\b"); break;
                case '\f': sb.Append("\\f"); break;
                default:
                    if (c < 0x20) sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    else sb.Append(c);
                    break;
            }
        }

        sb.Append('"');
    }

    /// <summary>
    /// Python's <c>repr(x)</c> of a float: the shortest digits that round-trip, in fixed notation when the decimal
    /// exponent is in (-4, 16], else as <c>d.ddde±XX</c>; integral values keep ".0".
    /// </summary>
    public static string Repr(double x)
    {
        if (double.IsNaN(x)) return "nan";
        if (double.IsInfinity(x)) return x > 0 ? "inf" : "-inf";
        bool neg = double.IsNegative(x);
        if (x == 0) return neg ? "-0.0" : "0.0";
        // .NET's "R" is the shortest round-trip string (since .NET Core 3.0); take its digits and exponent
        string shortest = Math.Abs(x).ToString("R", CultureInfo.InvariantCulture);
        (string digits, int decpt) = Decompose(shortest);
        var sb = new StringBuilder();
        if (neg) sb.Append('-');
        if (decpt <= -4 || decpt > 16)
        {
            sb.Append(digits[0]);
            if (digits.Length > 1) sb.Append('.').Append(digits, 1, digits.Length - 1);
            int e = decpt - 1;
            sb.Append('e').Append(e < 0 ? '-' : '+').Append(Math.Abs(e).ToString("00", CultureInfo.InvariantCulture));
        }
        else if (decpt <= 0)
        {
            sb.Append("0.").Append('0', -decpt).Append(digits);
        }
        else if (decpt >= digits.Length)
        {
            sb.Append(digits).Append('0', decpt - digits.Length).Append(".0");
        }
        else
        {
            sb.Append(digits, 0, decpt).Append('.').Append(digits, decpt, digits.Length - decpt);
        }

        return sb.ToString();
    }

    /// <summary>Digits (no leading / trailing zeros) and decimal-point position (value = 0.digits × 10^decpt) of a .NET number string.</summary>
    private static (string Digits, int Decpt) Decompose(string s)
    {
        int exp = 0;
        int e = s.IndexOfAny(['E', 'e']);
        if (e >= 0)
        {
            exp = int.Parse(s.AsSpan(e + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
            s = s[..e];
        }

        int dot = s.IndexOf('.');
        string intPart = dot >= 0 ? s[..dot] : s;
        string frac = dot >= 0 ? s[(dot + 1)..] : "";
        string all = intPart + frac;
        int decpt = intPart.Length + exp;
        int lead = 0;
        while (lead < all.Length - 1 && all[lead] == '0') lead++;
        all = all[lead..];
        decpt -= lead;
        all = all.TrimEnd('0');
        if (all.Length == 0) all = "0";
        return (all, decpt);
    }

    /// <summary>
    /// Python's <c>f"{x:.{n}f}"</c>: the exact binary value rounded half to even at <paramref name="n"/> decimals (where
    /// .NET's "F" format rounds half away from zero), the sign kept on a negative value that rounds to zero.
    /// </summary>
    public static string Fixed(double x, int n)
    {
        if (double.IsNaN(x)) return "nan";
        if (double.IsInfinity(x)) return x > 0 ? "inf" : "-inf";
        long bits = BitConverter.DoubleToInt64Bits(x);
        bool negative = bits < 0;
        int exponent = (int)((bits >> 52) & 0x7FF);
        long mantissa = bits & 0xFFFFFFFFFFFFFL;
        if (exponent == 0) exponent = 1;
        else mantissa |= 1L << 52;
        exponent -= 1075;
        BigInteger scaled = new BigInteger(mantissa) * BigInteger.Pow(10, n);
        BigInteger q;
        if (exponent >= 0)
        {
            q = scaled << exponent;
        }
        else
        {
            BigInteger den = BigInteger.One << -exponent;
            q = BigInteger.DivRem(scaled, den, out BigInteger rem);
            BigInteger twice = rem * 2;
            if (twice > den || (twice == den && !q.IsEven)) q += 1;
        }

        string digits = q.ToString(CultureInfo.InvariantCulture);
        if (n > 0)
        {
            if (digits.Length <= n) digits = new string('0', n - digits.Length + 1) + digits;
            digits = digits[..^n] + "." + digits[^n..];
        }

        return negative ? "-" + digits : digits;
    }
}
