# Punto 5. Benchmark de generación NumPy

Se comparan Qwen2.5-Coder 1.5B y DeepSeek-Coder 1.3B en sus variantes originales y ajustadas. Para cada modelo se usan cinco generaciones independientes por caso. Se evalúan cuatro casos de la partición de evaluación del punto 3, uno por familia, con dos casos de textos y dos de palabras codificadas. El script verifica el SHA-256 del dataset y confirma que estas familias no aparezcan en entrenamiento o validación.

Cada modelo recibe el mismo requerimiento y contrato de funciones. Las semillas distinguen los cinco intentos y se mantienen iguales entre modelos para facilitar la comparación. Se registran la configuración de Ollama, los identificadores de los modelos y la respuesta íntegra de cada intento. Los modelos se cargan secuencialmente en la VM.

El evaluador revisa sintaxis e importaciones, verifica dimensiones, convergencia, estabilidad de softmax con logits extremos e IDs de inferencia. Repite el entrenamiento con etiquetas permutadas para comprobar que la inferencia dependa de las etiquetas. Las pruebas se ejecutan en un subproceso con límites de CPU, memoria y tiempo. La autoprueba usa las soluciones de referencia y confirma el rechazo de una importación de un framework prohibido.

## Ejecución en Ubuntu

Coloca `punto_05/` al lado de `punto_03/` en la VM. Deja Ollama activo con los cuatro modelos de los puntos 2 y 4. Desde la carpeta que contiene ambos directorios ejecuta:

```sh
python3 punto_05/benchmark.py --preflight
python3 punto_05/benchmark.py
python3 punto_05/benchmark.py --resumen
```

El benchmark se puede reanudar con el mismo comando y la misma configuración. Cada intento queda guardado al completarse. El cálculo de cada prompt exige los cinco intentos. El promedio general de un modelo exige los cuatro prompts completos.

## Interpretación

Con `n` muestras, `c` soluciones correctas y `k` intentos, se estima `pass@k = 1 - C(n-c,k)/C(n,k)`, donde C es el coeficiente binomial. Cada modelo se resume con el promedio de los casos correspondientes. La comparación de la destilación se expresa en puntos porcentuales para cada familia. Los resultados describen esta muestra de cuatro casos.

Los archivos finales se guardan en `punto_05/resultados`. `configuracion.json` fija la corrida, `resumen.json` contiene las métricas por modelo y dominio, y `por_prompt.csv` permite revisar cada tarea. Las subcarpetas contienen los resultados individuales, con la semilla, el tiempo, la respuesta y la etapa de evaluación.

Referencia de la métrica: Chen et al., *Evaluating Large Language Models Trained on Code* (2021), https://arxiv.org/abs/2107.03374.
