# Converts Devanagari text to vector outlines (needs Windows text shaping).
Add-Type -AssemblyName PresentationCore, WindowsBase
$out = @{}
$items = @{
  yoddha = [string]::new([char[]](0x92F,0x94B,0x926,0x94D,0x927,0x93E))
  motto  = [string]::new([char[]](0x927,0x948,0x930,0x94D,0x92F,0x20,0xB7,0x20,0x932,0x915,0x94D,0x937,0x94D,0x92F,0x20,0xB7,0x20,0x935,0x93F,0x91C,0x92F))
}
$face = [Windows.Media.Typeface]::new([Windows.Media.FontFamily]::new('Nirmala UI'), [Windows.FontStyles]::Normal, [Windows.FontWeights]::Bold, [Windows.FontStretches]::Normal)
foreach ($k in $items.Keys) {
  $ft = [Windows.Media.FormattedText]::new($items[$k], [Globalization.CultureInfo]::GetCultureInfo('hi-IN'), [Windows.FlowDirection]::LeftToRight, $face, 100, [Windows.Media.Brushes]::Black)
  $geo = $ft.BuildGeometry([Windows.Point]::new(0, 0)).GetOutlinedPathGeometry()
  $d = $geo.ToString([Globalization.CultureInfo]::InvariantCulture) -replace '^F\d', ''
  $out[$k] = @{ d = $d; w = $ft.Width; h = $ft.Height }
}
$out | ConvertTo-Json | Set-Content -Encoding utf8 "$PSScriptRoot\deva.json"
