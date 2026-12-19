using System.Runtime.InteropServices;

namespace NanoOcr.Pdf;

/// <summary>pdfium's <c>FS_RECTF</c>: left, top, right, bottom (float).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct FsRectF
{
    public float Left, Top, Right, Bottom;
}

/// <summary>pdfium's <c>FS_MATRIX</c>: a, b, c, d, e, f (float).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct FsMatrix
{
    public float A, B, C, D, E, F;
}

/// <summary>pdfium's <c>FPDF_LIBRARY_CONFIG</c> at version 2 (what pypdfium2's <c>init_lib</c> passes).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct FpdfLibraryConfig
{
    public int Version;
    public IntPtr UserFontPaths;
    public IntPtr Isolate;
    public uint V8EmbedderSlot;
}

/// <summary>
/// The PDFium entry points the text layer and the renderer use: the same calls pypdfium2 makes (the binary is
/// bblanchon's pdfium-binaries build 126.0.6462, byte-identical to the libpdfium.so pypdfium2 4.30.0 bundles). PDFium is
/// not thread-safe: every call goes through <see cref="Lock"/>.
/// </summary>
internal static partial class Pdfium
{
    private const string Lib = "pdfium";

    /// <summary>Serializes all PDFium calls in the process.</summary>
    public static readonly Lock Lock = new();

    private static bool _initialized;

    public const int FPDF_ANNOT = 0x01;
    public const int FPDF_GRAYSCALE = 0x08;
    public const int FPDFBitmap_Gray = 1;
    public const int FPDF_PAGEOBJ_TEXT = 1;
    public const int FPDF_PAGEOBJ_PATH = 2;
    public const int FPDF_PAGEOBJ_IMAGE = 3;
    public const int FPDF_PAGEOBJ_FORM = 5;
    public const int FPDF_TEXTRENDERMODE_INVISIBLE = 3;
    public const int FPDF_SEGMENT_LINETO = 0;
    public const int FPDF_ANNOT_WIDGET = 20;
    public const uint FPDF_ERR_PASSWORD = 4;

    /// <summary>Initializes the library once (pypdfium2 initializes it when imported).</summary>
    public static void EnsureInitialized()
    {
        lock (Lock)
        {
            if (!_initialized)
            {
                Init();
                _initialized = true;
            }
        }
    }

    /// <summary>
    /// <c>_library_scope.destroy_lib(); init_lib()</c>: a fresh library, so no font state survives from an earlier
    /// document (Converter.convert does this before each PDF while no other document is open).
    /// </summary>
    public static void Reinitialize()
    {
        lock (Lock)
        {
            if (_initialized) FPDF_DestroyLibrary();
            Init();
            _initialized = true;
        }
    }

    private static void Init()
    {
        var config = new FpdfLibraryConfig { Version = 2 };
        FPDF_InitLibraryWithConfig(ref config);
    }

    [LibraryImport(Lib)]
    public static partial void FPDF_InitLibraryWithConfig(ref FpdfLibraryConfig config);

    [LibraryImport(Lib)]
    public static partial void FPDF_DestroyLibrary();

    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    public static partial IntPtr FPDF_LoadMemDocument64(IntPtr data, nuint size, string? password);

    [LibraryImport(Lib)]
    public static partial void FPDF_CloseDocument(IntPtr doc);

    [LibraryImport(Lib)]
    public static partial uint FPDF_GetLastError();

    [LibraryImport(Lib)]
    public static partial int FPDF_GetPageCount(IntPtr doc);

    [LibraryImport(Lib)]
    public static partial IntPtr FPDF_LoadPage(IntPtr doc, int index);

    [LibraryImport(Lib)]
    public static partial void FPDF_ClosePage(IntPtr page);

    [LibraryImport(Lib)]
    public static partial float FPDF_GetPageWidthF(IntPtr page);

    [LibraryImport(Lib)]
    public static partial float FPDF_GetPageHeightF(IntPtr page);

    [LibraryImport(Lib)]
    public static partial int FPDFPage_GetRotation(IntPtr page);

    [LibraryImport(Lib)]
    public static partial IntPtr FPDFBitmap_CreateEx(int width, int height, int format, IntPtr firstScan, int stride);

    // void in pdfium 6462 (a later API change made it return FPDF_BOOL)
    [LibraryImport(Lib)]
    public static partial void FPDFBitmap_FillRect(IntPtr bitmap, int left, int top, int width, int height, uint color);

    [LibraryImport(Lib)]
    public static partial IntPtr FPDFBitmap_GetBuffer(IntPtr bitmap);

    [LibraryImport(Lib)]
    public static partial int FPDFBitmap_GetStride(IntPtr bitmap);

    [LibraryImport(Lib)]
    public static partial void FPDFBitmap_Destroy(IntPtr bitmap);

    [LibraryImport(Lib)]
    public static partial void FPDF_RenderPageBitmap(IntPtr bitmap, IntPtr page, int startX, int startY, int sizeX, int sizeY, int rotate, int flags);

    [LibraryImport(Lib)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool FPDF_PageToDevice(IntPtr page, int startX, int startY, int sizeX, int sizeY, int rotate, double pageX, double pageY, out int deviceX, out int deviceY);

    // ---------------------------------------------------------------- text page
    [LibraryImport(Lib)]
    public static partial IntPtr FPDFText_LoadPage(IntPtr page);

    [LibraryImport(Lib)]
    public static partial void FPDFText_ClosePage(IntPtr textPage);

    [LibraryImport(Lib)]
    public static partial int FPDFText_CountChars(IntPtr textPage);

    [LibraryImport(Lib)]
    public static partial uint FPDFText_GetUnicode(IntPtr textPage, int index);

    [LibraryImport(Lib)]
    public static partial int FPDFText_HasUnicodeMapError(IntPtr textPage, int index);

    [LibraryImport(Lib)]
    public static partial float FPDFText_GetCharAngle(IntPtr textPage, int index);

    [LibraryImport(Lib)]
    public static partial int FPDFText_GetCharBox(IntPtr textPage, int index, ref double left, ref double right, ref double bottom, ref double top);

    [LibraryImport(Lib)]
    public static partial int FPDFText_GetLooseCharBox(IntPtr textPage, int index, ref FsRectF rect);

    [LibraryImport(Lib)]
    public static partial double FPDFText_GetFontSize(IntPtr textPage, int index);

    [LibraryImport(Lib)]
    public static partial int FPDFText_GetMatrix(IntPtr textPage, int index, out FsMatrix matrix);

    [LibraryImport(Lib)]
    public static partial int FPDFText_GetCharOrigin(IntPtr textPage, int index, out double x, out double y);

    [LibraryImport(Lib)]
    public static partial int FPDFText_IsGenerated(IntPtr textPage, int index);

    [LibraryImport(Lib)]
    public static partial int FPDFText_GetFontWeight(IntPtr textPage, int index);

    [LibraryImport(Lib)]
    public static unsafe partial nuint FPDFText_GetFontInfo(IntPtr textPage, int index, byte* buffer, nuint buflen, int* flags);

    [LibraryImport(Lib)]
    public static partial int FPDFText_GetFillColor(IntPtr textPage, int index, out uint r, out uint g, out uint b, out uint a);

    // ---------------------------------------------------------------- page objects
    [LibraryImport(Lib)]
    public static partial int FPDFPage_CountObjects(IntPtr page);

    [LibraryImport(Lib)]
    public static partial IntPtr FPDFPage_GetObject(IntPtr page, int index);

    [LibraryImport(Lib)]
    public static partial int FPDFPageObj_GetType(IntPtr obj);

    [LibraryImport(Lib)]
    public static partial int FPDFPageObj_GetBounds(IntPtr obj, out float left, out float bottom, out float right, out float top);

    [LibraryImport(Lib)]
    public static partial int FPDFPageObj_GetMatrix(IntPtr obj, out FsMatrix matrix);

    [LibraryImport(Lib)]
    public static partial int FPDFPageObj_GetFillColor(IntPtr obj, out uint r, out uint g, out uint b, out uint a);

    [LibraryImport(Lib)]
    public static partial int FPDFPageObj_GetStrokeColor(IntPtr obj, out uint r, out uint g, out uint b, out uint a);

    [LibraryImport(Lib)]
    public static partial int FPDFPageObj_GetStrokeWidth(IntPtr obj, ref float width);

    [LibraryImport(Lib)]
    public static partial int FPDFPageObj_GetDashCount(IntPtr obj);

    [LibraryImport(Lib)]
    public static partial int FPDFFormObj_CountObjects(IntPtr form);

    [LibraryImport(Lib)]
    public static partial IntPtr FPDFFormObj_GetObject(IntPtr form, uint index);

    [LibraryImport(Lib)]
    public static partial int FPDFTextObj_GetTextRenderMode(IntPtr text);

    [LibraryImport(Lib)]
    public static partial int FPDFPath_GetDrawMode(IntPtr path, ref int fillMode, ref int stroke);

    [LibraryImport(Lib)]
    public static partial int FPDFPath_CountSegments(IntPtr path);

    [LibraryImport(Lib)]
    public static partial IntPtr FPDFPath_GetPathSegment(IntPtr path, int index);

    [LibraryImport(Lib)]
    public static partial int FPDFPathSegment_GetPoint(IntPtr segment, out float x, out float y);

    [LibraryImport(Lib)]
    public static partial int FPDFPathSegment_GetType(IntPtr segment);

    // ---------------------------------------------------------------- annotations and links
    [LibraryImport(Lib)]
    public static partial int FPDFPage_GetAnnotCount(IntPtr page);

    [LibraryImport(Lib)]
    public static partial IntPtr FPDFPage_GetAnnot(IntPtr page, int index);

    [LibraryImport(Lib)]
    public static partial void FPDFPage_CloseAnnot(IntPtr annot);

    [LibraryImport(Lib)]
    public static partial int FPDFAnnot_GetSubtype(IntPtr annot);

    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    public static partial int FPDFAnnot_HasKey(IntPtr annot, string key);

    [LibraryImport(Lib)]
    public static partial int FPDFAnnot_GetRect(IntPtr annot, out FsRectF rect);

    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    public static unsafe partial nuint FPDFAnnot_GetStringValue(IntPtr annot, string key, ushort* buffer, nuint buflen);

    [LibraryImport(Lib)]
    public static partial int FPDFLink_Enumerate(IntPtr page, ref int startPos, out IntPtr link);

    [LibraryImport(Lib)]
    public static partial int FPDFLink_GetAnnotRect(IntPtr link, out FsRectF rect);

    [LibraryImport(Lib)]
    public static partial IntPtr FPDFLink_LoadWebLinks(IntPtr textPage);

    [LibraryImport(Lib)]
    public static partial int FPDFLink_CountWebLinks(IntPtr webLinks);

    [LibraryImport(Lib)]
    public static partial int FPDFLink_CountRects(IntPtr webLinks, int linkIndex);

    [LibraryImport(Lib)]
    public static partial int FPDFLink_GetRect(IntPtr webLinks, int linkIndex, int rectIndex, out double left, out double top, out double right, out double bottom);

    [LibraryImport(Lib)]
    public static partial void FPDFLink_CloseWebLinks(IntPtr webLinks);
}
