# Resultados verificados en Ubuntu

El servidor `cesmag-numpy` negoció MCP **2025-11-25** sobre `stdio`. Se verificaron `initialize`, `tools/list`, `resources/list` y `resources/read`. La traza contiene seis llamadas de herramientas exitosas. En cada caso el cliente envió `guardar_codigo`, `entrenar_numpy` e `inferir`. Los hashes del código y de los archivos `pesos.npz` coincidieron con los registrados en las respuestas MCP.

| Caso | Arquitectura | Pérdida inicial | Pérdida final | Exactitud de prueba | Tiempo de herramientas locales |
|---|---|---:|---:|---:|---:|
| Textos | TF-IDF, ReLU, 16 neuronas | 1,142902 | 0,004723 | 6/6 | 0,1202 s |
| Palabras codificadas | One-hot posicional, tanh, 16 neuronas | 1,104728 | 0,003762 | 6/6 | 0,1186 s |

El tiempo suma las tres operaciones del servidor para cada caso. La generación del código se hizo en la sesión de GPT-6 en Codex y quedó fuera de ese cronómetro. El cliente de terminal transmitió las operaciones de Codex al servidor local.

Se usaron 12 ejemplos etiquetados y seis consultas sintéticas por caso, con las mismas particiones del punto 6. Los resultados originales están en `~/evidencias/punto_07/resultados/prueba/`. En la VM se comprobó la integridad de `~/evidencias/CESMAG_Punto_07_Evidencias.zip`, que contiene la traza original, el resumen, el código guardado, los pesos y las predicciones.
