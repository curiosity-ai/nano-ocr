namespace NanoOcr;

/// <summary>An input file that is not a PDF or a readable image.</summary>
public sealed class InputException(string message, Exception? inner = null) : Exception(message, inner);
