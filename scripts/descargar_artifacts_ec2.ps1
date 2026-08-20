<#!
.SYNOPSIS
Descarga los modelos y resultados de una EC2 sin mezclar artefactos antiguos.

.EXAMPLE
.\scripts\descargar_artifacts_ec2.ps1 `
  -RemoteHost 18.123.45.67 `
  -KeyPath C:\ruta\laboratorio.pem
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$RemoteHost,

    [Parameter(Mandatory)]
    [string]$KeyPath,

    [string]$RemoteUser = "ubuntu",
    [string]$RemoteProject = "~/monster-auditor",
    [string]$Destination = ".\from-ec2"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $KeyPath -PathType Leaf)) {
    throw "No existe la llave: $KeyPath"
}
if (Test-Path -LiteralPath $Destination) {
    throw "El destino ya existe: $Destination. Elige una carpeta nueva para no mezclar resultados."
}

New-Item -ItemType Directory -Path $Destination | Out-Null
$remoteArtifacts = "${RemoteUser}@${RemoteHost}:${RemoteProject}/artifacts"
& scp -i $KeyPath -r $remoteArtifacts $Destination
if ($LASTEXITCODE -ne 0) {
    throw "scp fallo; no se copiaron artefactos confirmados."
}

$downloaded = Join-Path $Destination "artifacts"
if (-not (Test-Path -LiteralPath (Join-Path $downloaded "onnx\binary.onnx"))) {
    throw "La descarga termino, pero falta onnx\\binary.onnx. Revisa que export_onnx.py termino en EC2."
}
if (-not (Test-Path -LiteralPath (Join-Path $downloaded "onnx\flavor.onnx"))) {
    throw "La descarga termino, pero falta onnx\\flavor.onnx."
}

Write-Host "Artefactos descargados en: $downloaded"
Write-Host "Ahora copia ese contenido a artifacts/ del proyecto y ejecuta npm run sync:models."
