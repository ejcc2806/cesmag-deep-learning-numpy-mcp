# Guía de reproducción

Ejecuta los comandos desde la raíz del repositorio en Ubuntu. Los registros del taller ya están versionados y se pueden consultar directamente desde GitHub.

## Preparar el entorno

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 docs/verificar_entrega.py
```

Instala Ollama y carga las variantes base según [el punto 2](../punto_02/README.md). Para usar el agente o repetir el benchmark completo, importa las variantes ajustadas con [el procedimiento del punto 4](../punto_04/README.md).

## Validación y benchmark

```bash
python3 punto_03/validar_dataset.py --salida /tmp/cesmag-validacion.json
python3 punto_05/benchmark.py --preflight
python3 punto_05/benchmark.py --salida /tmp/cesmag-benchmark-nuevo
```

El benchmark lanza 80 generaciones en Ollama. La carpeta de salida nueva permite conservar la corrida original del repositorio.

## Agente con caché

```bash
python3 punto_06/demostracion.py --salida /tmp/cesmag-agente-nuevo
```

El script ensaya una tarea nueva y la repetición de cada dominio. Para inspeccionar la evidencia original de una vez:

```bash
python3 punto_06/demostracion.py --mostrar punto_06/resultados_finales/prueba_atjxll72/demostracion.json
```

## Servidor MCP

Desde `punto_07/`, usa los comandos del [README de MCP](../punto_07/README.md) con un identificador nuevo en `--corrida`. El repositorio contiene los dos módulos generados por GPT en `soluciones/` y el registro original en `resultados/prueba/`. Para consultar ese registro:

```bash
python3 punto_07/evidencia.py punto_07/resultados/prueba
```

## Comparación

```bash
python3 punto_08/comparar.py --mostrar
```

Las medidas originales están en [comparacion.json](../punto_08/resultados/comparacion.json). Para repetir la auditoría de inferencia y las mediciones locales, ejecuta `python3 punto_08/comparar.py` en la VM con Qwen ajustado instalado. La comparación resuelve los artefactos de ambos flujos desde la raíz del repositorio.
