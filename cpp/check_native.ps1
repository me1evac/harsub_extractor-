param(
    [string]$Compiler = "D:\Code\C_test_version\MinGW\bin\g++.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$CacheDir = Join-Path $RepoRoot ".hardsub_cache\cpp_check"
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

if (-not (Test-Path $Compiler)) {
    $cmd = Get-Command g++ -ErrorAction SilentlyContinue
    if ($cmd) {
        $Compiler = $cmd.Source
    } else {
        throw "MinGW g++ compiler not found at $Compiler"
    }
}

$StrictFlags = @(
    "-std=c++20",
    "-D_GLIBCXX_ASSERTIONS",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Werror",
    "-Wshadow",
    "-Wconversion",
    "-Wsign-conversion",
    "-Wnull-dereference",
    "-Wold-style-cast",
    "-Wcast-qual",
    "-Wformat=2"
)

# 1. Static analysis pass (-fanalyzer + strict C++20 warnings as errors) across all C++ files
$CppFiles = Get-ChildItem -Path $PSScriptRoot -Filter "*.cpp"
foreach ($f in $CppFiles) {
    Write-Host "[static-analysis] $($f.Name)"
    & $Compiler -O2 @StrictFlags -fanalyzer -fsyntax-only $f.FullName
    if ($LASTEXITCODE -ne 0) {
        throw "Static analysis failed on $($f.Name)"
    }
}

# 2. Rebuild native DLL cleanly under strict flags
& (Join-Path $PSScriptRoot "build_native.ps1") -Compiler $Compiler

# 3. Compile & execute C++ deterministic fuzzer against the DLL
$FuzzSrc = Join-Path $PSScriptRoot "fuzz_native.cpp"
$FuzzExe = Join-Path $CacheDir "fuzz_native.exe"
$DllPath = Join-Path $RepoRoot "src\hardsub_extractor\bin\hardsub_native.dll"

Write-Host "[fuzz] Compiling fuzz_native.exe..."
& $Compiler -O2 @StrictFlags $FuzzSrc $DllPath -o $FuzzExe `
    -static-libgcc -static-libstdc++ "-Wl,-Bstatic" -lwinpthread "-Wl,-Bdynamic" -lopengl32
if ($LASTEXITCODE -ne 0) {
    throw "Fuzzer compilation failed"
}

$origPath = $env:PATH
try {
    $env:PATH = "$(Split-Path -Parent $DllPath);$origPath"
    & $FuzzExe
    if ($LASTEXITCODE -ne 0) {
        throw "Fuzzer failed with exit code $LASTEXITCODE"
    }
} finally {
    $env:PATH = $origPath
}
