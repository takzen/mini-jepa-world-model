$ErrorActionPreference = "Stop"
$pioBin = "$env:USERPROFILE\.platformio\packages\toolchain-atmelavr\bin"
$gcc = "$pioBin\avr-gcc.exe"
$objcopy = "$pioBin\avr-objcopy.exe"
$size = "$pioBin\avr-size.exe"
$atprogram = "C:\Program Files (x86)\Atmel\Studio\7.0\atbackend\atprogram.exe"

$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$out = Join-Path $dir "build"
New-Item -ItemType Directory -Force -Path $out | Out-Null

Write-Host "Compiling firmware for ATxmega256A3BU..."
& $gcc -mmcu=atxmega256a3bu -Os -Wall -Wextra -std=gnu11 "$dir\main.c" -o "$out\xmega_hil.elf"
& $objcopy -O ihex -R .eeprom "$out\xmega_hil.elf" "$out\xmega_hil.hex"
& $size -C --mcu=atxmega256a3bu "$out\xmega_hil.elf"

Write-Host "`nFlashing via Atmel-ICE (PDI)..."
& $atprogram -t atmelice -i PDI -d atxmega256a3bu program -fl -e --verify -f "$out\xmega_hil.hex"
Write-Host "Done!"
