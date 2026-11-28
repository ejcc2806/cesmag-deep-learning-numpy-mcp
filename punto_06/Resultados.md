# Demostración del agente local

Se ejecutó en la VM `DeepLearning-CESMAG` con el modelo `Tune_qwen2.5-coder-1.5b:latest`. En cada dominio se entrenó con 12 ejemplos etiquetados y se clasificaron seis consultas sintéticas.

| Dominio | Arquitectura | Primera ejecución | Reutilización de pesos | Exactitud |
|---|---|---:|---:|---:|
| Clasificación de textos | TF-IDF y ReLU con 16 neuronas | 2,9484 s | 0,0013 s | 6/6 |
| Inferencia de palabras | Codificación posicional y tanh con 16 neuronas | 3,0575 s | 0,0013 s | 6/6 |

Los tiempos son de extremo a extremo en una corrida. La pérdida de entrenamiento pasó de 1,102771 a 0,005267 para texto y de 1,085805 a 0,004516 para palabras. La demostración registró dos tareas nuevas y dos repeticiones con la misma firma. En cada repetición se deshabilitó el planificador de Ollama mediante una función que produciría un error si se invocara. Las probabilidades obtenidas y los archivos persistidos fueron idénticos. Una tercera ejecución con una consulta distinta conservó la firma en cada dominio.

Los archivos reales quedaron en la VM, agrupados en `~/evidencias/CESMAG_Punto_06_Evidencias.zip`. El ZIP de Ubuntu pasó la verificación de integridad. Contiene la demostración completa en JSON, los pesos NumPy, el código que sintetizó el agente, sus metadatos y las respuestas de Ollama.
