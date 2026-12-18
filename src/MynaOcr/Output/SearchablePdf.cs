using System.Text;
using MynaOcr.Core;
using MynaOcr.Imaging;
using MynaOcr.Pipeline;

namespace MynaOcr;

/// <summary>
/// Port of <c>export.SearchablePDF</c>: a searchable PDF built page by page, <see cref="Add"/> for each page then
/// <see cref="Save(Stream)"/>. Each page is its image as JPEG (<see cref="JpegEncoder"/>, cv2's encoder) with the page's
/// words as invisible text (render mode 3) on each word's box: a CID font whose codes are the document's own 2-byte code
/// table (Identity-H) with a ToUnicode map, so copy / search / pdftotext read the text, any script. Streams are
/// compressed with <see cref="Zlib"/> (zlib 1.3's deflate), so the file is byte-identical to Python's.
/// </summary>
public sealed class SearchablePdf
{
    /// <summary><c>export._ADV</c>: every glyph's advance (1/1000 em); the text is stretched per word (Tz) to its box.</summary>
    private const int Adv = 500;

    private readonly List<byte[]> objs = [];   // object k + 1 = objs[k]
    private readonly List<int> pages = [];
    private readonly Dictionary<int, int> codes = [];   // code point -> CID (1..65535), in order of first use
    private readonly int pagesId, tuId, font;

    public SearchablePdf()
    {
        pagesId = AddObj([]);
        tuId = AddObj([]);
        font = Font();
    }

    private static byte[] Ascii(string s) => Encoding.ASCII.GetBytes(s);

    private int AddObj(byte[] body)
    {
        objs.Add(body);
        return objs.Count;
    }

    /// <summary><c>SearchablePDF._hex</c>: the text as 2-byte codes of this document's code table.</summary>
    private string Hex(string text)
    {
        var sb = new StringBuilder();
        foreach (Rune r in text.EnumerateRunes())
        {
            int c = r.Value;
            if (!codes.TryGetValue(c, out int cid))
            {
                if (codes.Count >= 0xFFFF) c = 0xFFFD;   // table full: the replacement character
                if (!codes.TryGetValue(c, out cid))
                {
                    cid = codes.Count + 1;
                    codes[c] = cid;
                }
            }

            sb.Append(cid.ToString("X4", System.Globalization.CultureInfo.InvariantCulture));
        }

        return sb.ToString();
    }

    /// <summary><c>SearchablePDF._stream</c>.</summary>
    private int Stream(string dict, byte[] data, bool compress = true)
    {
        if (compress)
        {
            data = Zlib.Compress(data, 6);
            dict += " /Filter /FlateDecode";
        }

        return AddObj([.. Ascii($"<< {dict} /Length {data.Length} >>\nstream\n"), .. data, .. "\nendstream"u8]);
    }

    /// <summary><c>SearchablePDF._font</c>.</summary>
    private int Font()
    {
        int desc = AddObj(Ascii("<< /Type /FontDescriptor /FontName /MynaInvisible /Flags 4 /FontBBox [0 -200 1000 800] "
                                + "/ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"));
        int cid = AddObj(Ascii("<< /Type /Font /Subtype /CIDFontType2 /BaseFont /MynaInvisible "
                               + "/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
                               + $"/FontDescriptor {desc} 0 R /DW {Adv} /CIDToGIDMap /Identity >>"));
        return AddObj(Ascii("<< /Type /Font /Subtype /Type0 /BaseFont /MynaInvisible /Encoding /Identity-H "
                            + $"/DescendantFonts [{cid} 0 R] /ToUnicode {tuId} 0 R >>"));
    }

    private static string F(double x, int n) => PyJson.Fixed(x, n);

    /// <summary>
    /// <c>SearchablePDF.add(gray, page, dpi, jpeg_quality)</c>: appends a page, <paramref name="gray"/> (resized to the page
    /// with INTER_AREA when it differs) as JPEG with the page's words as invisible text. <paramref name="dpi"/>: the
    /// resolution of the page's pixel boxes (default: the page's own, see <see cref="Export.Resolution"/>).
    /// </summary>
    public void Add(GrayImage gray, Page page, double? dpi = null, int jpegQuality = 80)
    {
        double res = Export.Resolution(page, dpi);
        int h = page.Height, w = page.Width;
        GrayImage g = Export.AtPageSize(gray, page);
        byte[] jpg = JpegEncoder.Encode(g, jpegQuality);
        int img = Stream($"/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray "
                         + "/BitsPerComponent 8 /Filter /DCTDecode", jpg, compress: false);
        double sc = 72.0 / res;
        double pw = w * sc, ph = h * sc;
        var ops = new List<string> { $"q {F(pw, 3)} 0 0 {F(ph, 3)} 0 0 cm /Im0 Do Q", "BT 3 Tr" };
        foreach (Seg s in page.Segs)
        {
            foreach (Word word in s.Words)
            {
                string text = Export.Visual(PyUnicode.Strip(word.Text));
                if (text.Length == 0) continue;
                var (x0, y0, x1, y1) = Export.Norm(word.Box);
                int q = s.Quarter >= 0 ? s.Quarter % 4 : 0;
                var (along, across) = q % 2 == 0 ? (x1 - x0, y1 - y0) : (y1 - y0, x1 - x0);
                if (along <= 0 || across <= 0) continue;
                double fs0 = across * 0.85 * sc;
                double fs = fs0 > 1.0 ? fs0 : 1.0;   // max(1.0, ...)
                double m = Py.CodePoints(text).Length * Adv / 1000.0 * fs;
                double tz = 100.0 * along * sc / (m > 1e-3 ? m : 1e-3);
                double ox, oy;
                int dx, dy;
                switch (q)
                {
                    case 0: (ox, oy, dx, dy) = (x0, y1 - 0.18 * across, 1, 0); break;
                    case 1: (ox, oy, dx, dy) = (x0 + 0.18 * across, y0, 0, 1); break;   // runs down the page
                    case 2: (ox, oy, dx, dy) = (x1, y0 + 0.18 * across, -1, 0); break;
                    default: (ox, oy, dx, dy) = (x1 - 0.18 * across, y1, 0, -1); break;   // runs up the page
                }

                int a = dx, bb = -dy;
                ops.Add($"/F0 {F(fs, 2)} Tf {F(tz, 2)} Tz {a} {bb} {-bb} {a} {F(ox * sc, 2)} {F(ph - oy * sc, 2)} Tm <{Hex(text)}> Tj");
            }
        }

        ops.Add("ET");
        int content = Stream("", Ascii(string.Join("\n", ops)));
        pages.Add(AddObj(Ascii($"<< /Type /Page /Parent {pagesId} 0 R /MediaBox [0 0 {F(pw, 3)} {F(ph, 3)}] "
                               + $"/Resources << /XObject << /Im0 {img} 0 R >> /Font << /F0 {font} 0 R >> >> "
                               + $"/Contents {content} 0 R >>")));
    }

    /// <summary><c>export._tounicode</c>: the ToUnicode CMap for the document's code table (UTF-16BE, at most 100 entries per bfchar block).</summary>
    private byte[] ToUnicode()
    {
        var pairs = codes.Select(kv => (Cid: kv.Value, Cp: kv.Key)).OrderBy(p => p.Cid).ToList();
        var blocks = new List<string>();
        for (int i = 0; i < pairs.Count; i += 100)
        {
            var part = pairs.Skip(i).Take(100).ToList();
            string body = string.Join("\n", part.Select(p =>
                $"<{p.Cid:X4}> <{Convert.ToHexString(Encoding.BigEndianUnicode.GetBytes(char.ConvertFromUtf32(p.Cp)))}>"));
            blocks.Add($"{part.Count} beginbfchar\n{body}\nendbfchar");
        }

        string s = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
                   + "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
                   + "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
                   + "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
                   + string.Join("\n", blocks) + "\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n";
        return Ascii(s);
    }

    /// <summary><c>SearchablePDF.save(path)</c>, to a stream.</summary>
    public void Save(Stream output)
    {
        string kids = string.Join(" ", pages.Select(p => $"{p} 0 R"));
        var all = new List<byte[]>(objs);
        all[pagesId - 1] = Ascii($"<< /Type /Pages /Kids [{kids}] /Count {pages.Count} >>");
        byte[] cmap = Zlib.Compress(ToUnicode(), 6);
        all[tuId - 1] = [.. Ascii($"<< /Filter /FlateDecode /Length {cmap.Length} >>\nstream\n"), .. cmap, .. "\nendstream"u8];
        all.Add(Ascii($"<< /Type /Catalog /Pages {pagesId} 0 R >>"));
        int root = all.Count;
        using var @out = new MemoryStream();
        @out.Write([.. "%PDF-1.7\n%"u8, 0xE2, 0xE3, 0xCF, 0xD3, (byte)'\n']);
        var offs = new List<long>();
        for (int k = 0; k < all.Count; k++)
        {
            offs.Add(@out.Length);
            @out.Write(Ascii($"{k + 1} 0 obj\n"));
            @out.Write(all[k]);
            @out.Write("\nendobj\n"u8);
        }

        long xref = @out.Length;
        var sb = new StringBuilder();
        sb.Append($"xref\n0 {all.Count + 1}\n0000000000 65535 f \n");
        foreach (long o in offs) sb.Append($"{o:D10} 00000 n \n");
        sb.Append($"trailer\n<< /Size {all.Count + 1} /Root {root} 0 R >>\nstartxref\n{xref}\n%%EOF\n");
        @out.Write(Ascii(sb.ToString()));
        @out.Position = 0;
        @out.CopyTo(output);
    }

    /// <summary><c>SearchablePDF.save(path)</c>.</summary>
    public void Save(string path)
    {
        using FileStream f = File.Create(path);
        Save(f);
    }
}
