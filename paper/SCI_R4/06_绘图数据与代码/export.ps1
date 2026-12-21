$ErrorActionPreference='Stop'
$word=New-Object -ComObject Word.Application
$word.Visible=$false
$word.DisplayAlerts=0
try {
foreach($file in (Get-ChildItem -LiteralPath (Split-Path $PSScriptRoot) -Recurse -Filter '*.docx')){
 $doc=$word.Documents.Open($file.FullName,$false,$true)
 try{
 $dest=[System.IO.Path]::ChangeExtension($file.FullName,'pdf')
 $doc.ExportAsFixedFormat($dest,17)
 Write-Output "$dest $($doc.ComputeStatistics(2))"
 }finally{$doc.Close(0)}
}
}finally{$word.Quit()}

