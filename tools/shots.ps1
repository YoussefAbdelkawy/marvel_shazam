# Release screenshots from the emulator: one app start per line, result screen saved as PNG.
$adb = "C:\Users\yusef\AppData\Local\Android\Sdk\platform-tools\adb.exe"
$out = "C:\Users\yusef\PycharmProjects\marvel_shazam\docs\media\release"
$lines = @(
  @("movie",   "Dormammu, I have come to bargain"),
  @("unsure",  "Here is looking at you kid, we will always have Paris")
)
foreach ($l in $lines) {
  & $adb shell am force-stop com.yusef.marvelshazam
  & $adb shell "am start -n com.yusef.marvelshazam/.MainActivity --es text '$($l[1].Replace("'", "\'"))'" | Out-Null
  Start-Sleep 75
  & $adb shell screencap -p /sdcard/s.png
  & $adb pull /sdcard/s.png "$out\$($l[0]).png" | Out-Null
  "$($l[0]) done"
}
# idle screen
& $adb shell am force-stop com.yusef.marvelshazam
& $adb shell am start -n com.yusef.marvelshazam/.MainActivity | Out-Null
Start-Sleep 70
& $adb shell screencap -p /sdcard/s.png; & $adb pull /sdcard/s.png "$out\idle.png" | Out-Null
& $adb shell input tap 540 980; Start-Sleep 6
& $adb shell screencap -p /sdcard/s.png; & $adb pull /sdcard/s.png "$out\listening.png" | Out-Null
"all done"
