param(
    [string]$Compiler = "D:\Code\C_test_version\MinGW\bin\g++.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Sources = @(
    (Join-Path $PSScriptRoot "hardsub_native.cpp"),
    (Join-Path $PSScriptRoot "hardsub_compositor.cpp")
)
$OutDir = Join-Path $RepoRoot "src\hardsub_extractor\bin"
$OutDll = Join-Path $OutDir "hardsub_native.dll"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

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

Write-Host "Building $OutDll with strict C++20 + OpenGL GLSL standards..."
& $Compiler -O3 @StrictFlags -shared @Sources -o $OutDll `
    -static-libgcc -static-libstdc++ "-Wl,-Bstatic" -lwinpthread "-Wl,-Bdynamic" -lpsapi -lopengl32

if ($LASTEXITCODE -ne 0) {
    throw "Compilation failed with exit code $LASTEXITCODE"
}

$item = Get-Item $OutDll
Write-Host ("Built successfully: {0} ({1:N0} bytes)" -f $item.FullName, $item.Length)
