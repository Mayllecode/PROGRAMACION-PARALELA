@echo off
rem Abre el VISUAL con la consola en UTF-8 (para que se vean los acentos).
rem Maximiza la ventana antes de usarlo.
chcp 65001 > nul
color 0F
cd /d "%~dp0"
sismo_visual.exe
