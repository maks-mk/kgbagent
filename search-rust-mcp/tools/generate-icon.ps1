# Regenerate the application icon with Windows PowerShell or PowerShell 7 on Windows.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$assetDirectory = Join-Path (Split-Path -Parent $PSScriptRoot) 'assets'
[void][System.IO.Directory]::CreateDirectory($assetDirectory)
$sizes = @(16, 24, 32, 48, 64, 128, 256)
$images = [System.Collections.Generic.List[byte[]]]::new()

foreach ($size in $sizes) {
    # Render at 4x resolution so the small Explorer icons remain smooth.
    $bitmap = [System.Drawing.Bitmap]::new($size * 4, $size * 4)
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $graphics.ScaleTransform($size * 4 / 256.0, $size * 4 / 256.0)
    $background = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml('#192332'))
    $orange = [System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml('#F79352'), 20)
    $orange.StartCap = [System.Drawing.Drawing2D.LineCap]::Round
    $orange.EndCap = [System.Drawing.Drawing2D.LineCap]::Round
    $white = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml('#F5F7FA'))
    $path = [System.Drawing.Drawing2D.GraphicsPath]::new()
    try {
        $path.AddArc(8, 8, 80, 80, 180, 90)
        $path.AddArc(168, 8, 80, 80, 270, 90)
        $path.AddArc(168, 168, 80, 80, 0, 90)
        $path.AddArc(8, 168, 80, 80, 90, 90)
        $path.CloseFigure()
        $graphics.FillPath($background, $path)
        $graphics.DrawLine($orange, 157, 157, 205, 205)
        $graphics.DrawEllipse($orange, 49, 45, 126, 126)
        foreach ($dotX in @(79, 105, 131)) {
            $graphics.FillEllipse($white, $dotX, 100, 14, 14)
        }

        $resized = [System.Drawing.Bitmap]::new($size, $size)
        $resizer = [System.Drawing.Graphics]::FromImage($resized)
        $stream = [System.IO.MemoryStream]::new()
        try {
            $resizer.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
            $resizer.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
            $resizer.DrawImage($bitmap, 0, 0, $size, $size)
            $resized.Save($stream, [System.Drawing.Imaging.ImageFormat]::Png)
            $images.Add($stream.ToArray())
            if ($size -eq 256) {
                [System.IO.File]::WriteAllBytes((Join-Path $assetDirectory 'search-rust.png'), $stream.ToArray())
            }
        } finally {
            $stream.Dispose()
            $resizer.Dispose()
            $resized.Dispose()
        }
    } finally {
        $path.Dispose()
        $white.Dispose()
        $orange.Dispose()
        $background.Dispose()
        $graphics.Dispose()
        $bitmap.Dispose()
    }
}

# ICO directory followed by one PNG payload for each supported resolution.
$iconStream = [System.IO.MemoryStream]::new()
$writer = [System.IO.BinaryWriter]::new($iconStream)
try {
    $writer.Write([uint16]0)
    $writer.Write([uint16]1)
    $writer.Write([uint16]$sizes.Count)
    $offset = 6 + 16 * $sizes.Count
    for ($index = 0; $index -lt $sizes.Count; $index++) {
        $dimension = if ($sizes[$index] -eq 256) { 0 } else { $sizes[$index] }
        $writer.Write([byte]$dimension)
        $writer.Write([byte]$dimension)
        $writer.Write([byte]0)
        $writer.Write([byte]0)
        $writer.Write([uint16]1)
        $writer.Write([uint16]32)
        $writer.Write([uint32]$images[$index].Length)
        $writer.Write([uint32]$offset)
        $offset += $images[$index].Length
    }
    foreach ($image in $images) {
        $writer.Write($image)
    }
    $writer.Flush()
    [System.IO.File]::WriteAllBytes((Join-Path $assetDirectory 'search-rust.ico'), $iconStream.ToArray())
} finally {
    $writer.Dispose()
    $iconStream.Dispose()
}
Write-Output 'Generated assets/search-rust.ico (16-256 px) and assets/search-rust.png.'
