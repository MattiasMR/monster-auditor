# Limpieza final del proyecto.
#
#     .\limpiar.ps1              muestra que borraria, sin borrar nada
#     .\limpiar.ps1 -Aplicar     borra de verdad
#
# No toca modelos, datos preparados ni evidencia del experimento.

param([switch]$Aplicar)

$ErrorActionPreference = "Stop"

if (-not (Test-Path "config.py")) {
    Write-Host "Ejecuta esto desde la raiz de monster-auditor." -ForegroundColor Red
    exit 1
}

$borrar = @(
    @{ ruta = "__pycache__";           por = "cache de Python, se regenera" },
    @{ ruta = "data\__pycache__";      por = "cache de Python, se regenera" },
    @{ ruta = ".pytest_cache";         por = "cache de pytest, se regenera" },
    @{ ruta = "_demo";                 por = "salida de demo_phash.py, se regenera" },
    @{ ruta = "_version_anterior";     por = "la guia del proyecto viejo, ya no aplica" },
    @{ ruta = "reorganizar.ps1";       por = "ya cumplio su funcion" },
    @{ ruta = "estudiar\ANEXO_VERIFICACION_PROYECTO.md";
       por = "verifica el proyecto viejo; lo reemplaza ESTADO_ACTUAL.md" },
    @{ ruta = "estudiar\SIMULACRO_DEFENSA_Y_GYMKANA_MONSTER.md";
       por = "cita archivos que ya no existen (data\prepare_dataset.py, reports\)" },
    @{ ruta = "negativos_extra";       por = "reemplazado por negativos_dificiles\ (mismas imagenes a 224x224)" },
    @{ ruta = "soda_can";              por = "reemplazado por negativos_dificiles\ (mismas imagenes a 224x224)" },
    @{ ruta = "demo_phash.py";         por = "era didactico; el concepto ya esta en TEORIA_DESDE_CERO.md" },
    @{ ruta = "AluCan";                por = "194 MB de latas aplastadas vistas desde arriba: otro dominio, no se uso" },
    @{ ruta = "fotos_telefono";        por = "77 MB de originales; quedan a 224x224 en fotos_prueba\" }
)

$conservar = @(
    "artifacts\presence_antes  -> el baseline de la comparacion controlada, es evidencia",
    "fotos_prueba\             -> las 17 fotos del experimento, a 224x224 (250 KB)",
    "negativos_dificiles\      -> las 80 latas de otras marcas, a 224x224",
    "agregar_negativos.py, comparar.py, probar_carpeta.py",
    "                          -> el metodo del experimento; sin ellos no es reproducible"
)

Write-Host "`nSE BORRARIA:" -ForegroundColor Yellow
$total = 0
foreach ($item in $borrar) {
    if (Test-Path $item.ruta) {
        $total++
        Write-Host ("  {0,-52} {1}" -f $item.ruta, $item.por)
    }
}
if ($total -eq 0) { Write-Host "  (nada: ya esta limpio)" -ForegroundColor Green }

Write-Host "`nSE CONSERVA:" -ForegroundColor Green
$conservar | ForEach-Object { Write-Host "  $_" }

if (-not $Aplicar) {
    Write-Host "`nEsto fue solo una vista previa. Para borrar de verdad:" -ForegroundColor Cyan
    Write-Host "  .\limpiar.ps1 -Aplicar"
    exit 0
}

Write-Host "`nBorrando..." -ForegroundColor Yellow
foreach ($item in $borrar) {
    if (Test-Path $item.ruta) {
        Remove-Item $item.ruta -Recurse -Force
        Write-Host "  borrado: $($item.ruta)" -ForegroundColor DarkGray
    }
}
Write-Host "`nListo.`n" -ForegroundColor Green
Write-Host "Siguiente paso: dejar el proyecto en Git, que es lo que falta para" -ForegroundColor Cyan
Write-Host "que se pueda clonar en EC2."
Write-Host '  git add -A'
Write-Host '  git commit -m "Version simple: pipeline completo, graficos y documentacion"'
