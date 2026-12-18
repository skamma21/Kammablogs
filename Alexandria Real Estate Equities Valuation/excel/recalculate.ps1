# Recalculate the workbook in Microsoft Excel and save the cached values.
$path = Join-Path $PSScriptRoot "ARE_Valuation_Model.xlsx"
$excel = New-Object -ComObject Excel.Application
$excel.Visible = $false
$excel.DisplayAlerts = $false
try {
    $book = $excel.Workbooks.Open($path)
    $excel.CalculateFullRebuild()
    $book.Save()
    $book.Close($false)
} finally {
    $excel.Quit()
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($excel)
}
python (Join-Path $PSScriptRoot "clean_metadata.py") $path
