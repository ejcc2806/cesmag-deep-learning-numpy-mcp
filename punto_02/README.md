# 02 · Modelos base de código

Los modelos se descargaron en cuantización Q4_K_M y se probaron por separado en Ollama con contexto de 4096 tokens. Cada modelo recibió la misma solicitud de generación de código NumPy.

| Modelo | Tiempo total de la petición | Tokens generados | Tamaño informado por Ollama durante la prueba |
|---|---:|---:|---:|
| Qwen 2.5 Coder 1.5B | 14,653 s | 644 | 1,4 GB |
| DeepSeek-Coder 1.3B | 8,356 s | 354 | 1,7 GB |

Cada respuesta tuvo una longitud diferente. El [CSV](metricas.csv) conserva también la velocidad en tokens por segundo, el tiempo de carga y la RAM usada en la VM. Los registros completos están en [qwen.txt](qwen.txt) y [deepseek.txt](deepseek.txt).

```bash
ollama pull qwen2.5-coder:1.5b-instruct-q4_K_M
ollama pull deepseek-coder:1.3b-instruct-q4_K_M
ollama list
```
