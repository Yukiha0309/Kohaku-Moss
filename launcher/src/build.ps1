# Run in PowerShell 7 from a Windows machine with the VS 2022 Build Tools.
param([switch]$QA,[string]$Recovery="",[string]$OutputDir="")
$ErrorActionPreference='Stop'
$launcher=Split-Path -Parent $PSScriptRoot
$root=Split-Path -Parent $launcher
$bin=Join-Path $launcher 'bin'
$vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$compiler=& $vswhere -latest -products '*' -find 'MSBuild\Current\Bin\Roslyn\csc.exe' | Select-Object -First 1
if(!$compiler){throw 'Install Visual Studio Build Tools with MSBuild.'}
$exe=if ($QA){'KohakuTest.exe'}else{'琥珀炉.exe'}
if(!$OutputDir){$OutputDir=$root}
[IO.Directory]::CreateDirectory($OutputDir) | Out-Null
$icon=Join-Path $OutputDir 'kohaku.ico'
Add-Type -AssemblyName System.Drawing
function New-KohakuIcon([int]$size) {
    $bmp=[Drawing.Bitmap]::new($size,$size)
    $g=[Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode=[Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.ScaleTransform($size/44,$size/44)
    $path=[Drawing.Drawing2D.GraphicsPath]::new()
    $path.AddArc(0,0,24,24,180,90)
    $path.AddArc(20,0,24,24,270,90)
    $path.AddArc(20,20,24,24,0,90)
    $path.AddArc(0,20,24,24,90,90)
    $path.CloseFigure()
    $brush=[Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml('#087f71'))
    $g.FillPath($brush,$path)
    $brush.Color=[Drawing.ColorTranslator]::FromHtml('#ffce79')
    $g.FillEllipse($brush,26,8,9,9)
    $brush.Color=[Drawing.Color]::White
    $g.FillPolygon($brush,[Drawing.Point[]]@([Drawing.Point]::new(4,32),[Drawing.Point]::new(17,10),[Drawing.Point]::new(26,24),[Drawing.Point]::new(22,30),[Drawing.Point]::new(17,22),[Drawing.Point]::new(11,32)))
    $brush.Color=[Drawing.ColorTranslator]::FromHtml('#8de5cb')
    $g.FillPolygon($brush,[Drawing.Point[]]@([Drawing.Point]::new(17,32),[Drawing.Point]::new(28,15),[Drawing.Point]::new(40,32),[Drawing.Point]::new(32,32),[Drawing.Point]::new(28,25),[Drawing.Point]::new(24,32)))
    $ms=[IO.MemoryStream]::new()
    $bmp.Save($ms,[Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose();$path.Dispose();$bmp.Dispose();$brush.Dispose()
    $bytes=$ms.ToArray();$ms.Dispose()
    return ,$bytes
}
$sizes=@(16,24,32,48,64,128,256)
$w=[IO.BinaryWriter]::new([IO.File]::Create($icon))
try {
    $w.Write([uint16]0);$w.Write([uint16]1);$w.Write([uint16]$sizes.Count)
    $offset=6+16*$sizes.Count
    $buffers=@()
    foreach($size in $sizes){
        $bytes=New-KohakuIcon $size
        $w.Write([byte]($size%256));$w.Write([byte]($size%256));$w.Write([uint16]0)
        $w.Write([uint16]1);$w.Write([uint16]32);$w.Write([int]$bytes.Length);$w.Write([int]$offset)
        $buffers+=,$bytes
        $offset+=$bytes.Length
    }
    foreach($b in $buffers){$w.Write([byte[]]$b)}
} finally { $w.Dispose() }
$options=@('/nologo','/target:winexe','/platform:x64','/optimize+','/utf8output','/codepage:65001',"/win32icon:$icon","/out:$OutputDir\$exe",'/r:System.Web.Extensions.dll','/r:System.IO.Compression.dll',"/r:$bin\Microsoft.Web.WebView2.Core.dll","/r:$bin\Microsoft.Web.WebView2.WinForms.dll")
if($Recovery){$options+="/resource:$Recovery,Kohaku.Release"}
if($QA){$options+='/define:QA'}
& $compiler @options "$PSScriptRoot\*.cs"
if ($LASTEXITCODE) {throw 'Launcher build failed'}
# Load the two managed WebView2 assemblies from the app's private directory.
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'WebView.config') -Destination (Join-Path $OutputDir "$exe.config") -Force
