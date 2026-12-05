@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /EHsc /O2 /TP /std:c++14 /Fe:gen.exe gen.c main.c command.c util.c
