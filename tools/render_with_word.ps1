param([string]$QaSubdir = '.artifacts\qa')
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$qaRoot = Join-Path $taskRoot $QaSubdir
New-Item -ItemType Directory -Path $qaRoot -Force | Out-Null
$wordRenderer = New-Object -ComObject Word.Application
try {
    $wordRenderer.Visible = $false
    $wordRenderer.DisplayAlerts = 0
    foreach ($entry in @(@('01_Claude实施指导.docx','guide'), @('02_交流与审查记录.docx','review'))) {
        $source = Join-Path $taskRoot $entry[0]
        $pdf = Join-Path $qaRoot ($entry[1] + '.pdf')
        $document = $wordRenderer.Documents.Open($source, $false, $true)
        try {
            $document.Repaginate()
            $document.ExportAsFixedFormat($pdf, 17)
            Write-Output ($entry[1] + ' pages=' + $document.ComputeStatistics(2))
        } finally {
            $document.Close(0)
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($document)
        }
        $out = Join-Path $qaRoot $entry[1]
        New-Item -ItemType Directory -Force -Path $out | Out-Null
        & 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt\dependencies\native\poppler\Library\bin\pdftoppm.exe' -scale-to 1600 -png $pdf (Join-Path $out 'page')
    }
} finally {
    $wordRenderer.Quit()
    [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($wordRenderer)
}
