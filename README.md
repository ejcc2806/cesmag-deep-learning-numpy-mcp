<div align="center">

# Redes neuronales en NumPy · CESMAG

**Taller final de Deep Learning · Ingeniería de Sistemas · Octavo semestre**

Edwin Jaiver Cortés Cerón - Edison Esteban Caratar Poveda

[Resultados](#resultados) · [Evidencias por punto](#evidencias-por-punto) · [Guía de reproducción](docs/reproduccion.md)

</div>

El proyecto compara dos formas de construir una red neuronal para **clasificar textos** e **inferir categorías de palabras codificadas**. El primer flujo usa Qwen ajustado en Ollama y reutiliza los pesos mediante una caché local. El segundo utiliza GPT a través de un cliente que se comunica con un servidor MCP. Las redes de clasificación se entrenan con Python y NumPy en Ubuntu.

## Resultados

| Prueba | Resultado observado |
|---|---|
| Dataset destilado | **96 pares**. 64 de entrenamiento, 16 de validación y 16 reservados. Las 96 referencias NumPy aprobaron. |
| Ajuste de estudiantes | Qwen pasó de **0,822201 a 0,000974** y DeepSeek de **0,775031 a 0,008700** en pérdida de validación. |
| Benchmark de generación | **80 intentos** en cuatro requerimientos reservados. Las cuatro variantes obtuvieron **0 %** en pass@1, pass@2 y pass@3. Los fallos de importación bajaron de **33/40 a 2/40** tras el ajuste. |
| Agente con caché | **12/12** consultas acertadas. La repetición cargó los pesos con **cero llamadas a Ollama y cero reentrenamientos**. |
| Flujo MCP | **12/12** consultas acertadas. La traza registra el guardado del código, el entrenamiento y la inferencia con pesos `.npz`. |
| Comparación | Con pesos guardados y procesos nuevos, las medianas fueron **46,8–47,2 ms** para el agente con caché y **71,2–72,2 ms** para la ruta MCP. |

Los resultados del benchmark corresponden a **4 de los 16 requerimientos reservados**, con cinco muestras por modelo y requerimiento. La exactitud del agente y de MCP corresponde a 12 consultas sintéticas. Las medianas comparan inferencia local con pesos guardados. El [informe comparativo](punto_08/Informe_comparativo.md) detalla el alcance de la cronometría de GPT, la RAM, la conectividad, la privacidad y el costo de API.

### Curvas de ajuste en Colab

| Qwen 2.5 Coder 1.5B | DeepSeek-Coder 1.3B |
|---|---|
| ![Curva original de pérdida de entrenamiento y validación de Qwen](punto_04/Tune_qwen2.5-coder-1.5b/curvas_perdida.png) | ![Curva original de pérdida de entrenamiento y validación de DeepSeek](punto_04/Tune_deepseek-coder-1.3b/curvas_perdida.png) |

## Evidencias por punto

| Punto | Implementación y evidencia |
|---|---|
| **01 · Máquina virtual** | [Configuración](punto_01/README.md), [recursos antes](punto_01/recursos_antes.txt) y [durante la inferencia](punto_01/recursos_durante.txt). |
| **02 · Modelos base** | [Despliegue](punto_02/README.md), [métricas](punto_02/metricas.csv) y registros independientes de [Qwen](punto_02/qwen.txt) y [DeepSeek](punto_02/deepseek.txt). |
| **03 · Destilación** | [Dataset y validador](punto_03/), [manifiesto](punto_03/manifest.json) y [96 validaciones originales](punto_03/validacion_numpy.json). |
| **04 · Ajuste** | [Cuaderno ejecutado](punto_04/ajuste_gpu.ipynb), [reproducción y registros](punto_04/README.md), [Qwen ajustado](punto_04/Tune_qwen2.5-coder-1.5b/) y [DeepSeek ajustado](punto_04/Tune_deepseek-coder-1.3b/). |
| **05 · Benchmark** | [Evaluación](punto_05/benchmark.py), [validador](punto_05/validar.py), [resultados por caso](punto_05/resultados/por_prompt.csv) y [80 intentos originales](punto_05/resultados/). |
| **06 · Agente local** | [Agente](punto_06/agente.py), [demostración](punto_06/demostracion.py) y [registro, código generado y dos pesos NumPy](punto_06/resultados_finales/prueba_atjxll72/). |
| **07 · MCP** | [Cliente](punto_07/cliente.py), [servidor](punto_07/servidor_mcp.py), [registro JSON-RPC](punto_07/resultados/prueba/traza_mcp.jsonl) y [peso de texto](punto_07/resultados/prueba/texto/modelo/pesos.npz) y [de palabras](punto_07/resultados/prueba/palabra/modelo/pesos.npz). |
| **08 · Comparación** | [Informe](punto_08/Informe_comparativo.md), [script de medición](punto_08/comparar.py) y [mediciones originales](punto_08/resultados/comparacion.json). |

## Flujo del agente local

```mermaid
flowchart LR
    A["Requerimiento y datos"] --> B{"¿Existe el artefacto?"}
    B -->|Sí| D["Cargar pesos NumPy"]
    B -->|No| C["Proponer con Qwen, entrenar y guardar"]
    C --> D
    D --> E["Inferir categorías"]
```

El flujo MCP usa el contrato y los datos como recursos. Su secuencia de herramientas es `guardar_codigo` → `entrenar_numpy` → `inferir`.

## Reproducción

Trabaja en Ubuntu **24.04 LTS** con Python **3.12**, NumPy **1.26.4** y Ollama. La máquina de la práctica se configuró con **4 GB de RAM, 3 vCPU y 60 GB de disco**. Para empezar, consulta la [guía paso a paso](docs/reproduccion.md). Las redes y los pesos `.npz` de las demostraciones están en el repositorio. Los GGUF y adaptadores grandes de los modelos de lenguaje se conservan en los archivos del taller. El [punto 4](punto_04/README.md) documenta su exportación e importación.

```bash
python3 docs/verificar_entrega.py
```

Esta verificación confirma el manifiesto del dataset, los intentos del benchmark, las sumas SHA-256 de los pesos y la traza MCP. [Enunciado del taller en CESMAG](https://uv4.unicesmag.edu.co/mod/assign/view.php?id=739170).
