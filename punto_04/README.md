# 04 · Ajuste y despliegue de los modelos estudiante

El [cuaderno ejecutado](ajuste_gpu.ipynb) registra el ajuste QLoRA en una Tesla T4 de Google Colab. Cada ajuste usó 64 pares de entrenamiento y 16 de validación, dos épocas, 32 pasos, rango LoRA 16, alfa 32, tasa inicial 0,0002 y semilla 42. El ajuste externo usa las dependencias indicadas en el cuaderno. El entrenamiento de las redes sintetizadas en el taller usa Python y NumPy.

| Modelo | Duración de ajuste | Pérdida inicial de validación | Pérdida final de validación |
|---|---:|---:|---:|
| `Tune_qwen2.5-coder-1.5b` | 1672,797 s | 0,822201 | 0,000974 |
| `Tune_deepseek-coder-1.3b` | 1897,682 s | 0,775031 | 0,008700 |

Cada carpeta contiene la curva, hiperparámetros, historial, pérdida inicial, metadatos de exportación y una prueba original de Ollama en Ubuntu. Se conservan los registros de consola de [Qwen](qwen_consola.txt) y [DeepSeek](deepseek_consola.txt).

Los GGUF `Q4_K_M` ocupan aproximadamente **986 MB** y **873 MB**. Los artefactos de ese tamaño se obtienen desde el cuaderno ejecutado con los pasos de ajuste y exportación, o se toman de la copia del taller en el Mac. Su nombre, tamaño y SHA-256 están en los dos archivos `exportacion.json`. Para importar a Ollama, coloca cada GGUF dentro de su carpeta `Tune_` junto a sus metadatos y ejecuta el [importador](importar_en_vm.py):

```bash
python3 punto_04/importar_en_vm.py punto_04
```
