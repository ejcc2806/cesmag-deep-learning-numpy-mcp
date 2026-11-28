# Punto 3. Dataset para destilación supervisada de redes NumPy

Deep Learning, octavo semestre de Ingeniería de Sistemas, Universidad CESMAG.

Los requerimientos, soluciones y pruebas se construyeron con GPT como modelo maestro. Un generador reproducible expande las plantillas en 96 pares con variantes de representación, arquitectura, dimensiones, clases y ejemplos. Los datos son sintéticos. Cada registro incluye un requerimiento en español, una respuesta en el formato `messages`, el código NumPy y sus pruebas deterministas.

| Partición | Textos | Palabras codificadas | Total |
|---|---:|---:|---:|
| Entrenamiento | 32 | 32 | 64 |
| Validación | 8 | 8 | 16 |
| Evaluación reservada | 8 | 8 | 16 |
| **Total** | **48** | **48** | **96** |

Las familias de requerimientos se asignan completas a una única partición. El corpus pequeño de cada requerimiento también separa las muestras usadas para entrenar su red de las usadas para probarla. El vocabulario y el IDF se ajustan con los textos de entrenamiento de cada ejercicio.

## Contenido

- `train.jsonl` y `validation.jsonl` contienen los mensajes para el ajuste y su validación del punto 4.
- `evaluacion_prompts.jsonl` contiene los 16 requerimientos reservados para el punto 5. `evaluacion_referencias.jsonl` conserva las soluciones y pruebas para evaluar las generaciones.
- `construir_dataset.py` reconstruye los archivos. `manifest.json` registra el origen, los conteos y las sumas SHA-256 de los JSONL.
- `validar_dataset.py` ejecuta las referencias conocidas del paquete y escribe su resultado en `validacion_numpy.json`.

## Representaciones y pruebas

Los textos usan conteos, incidencia o TF-IDF suavizado y normalizado. Las secuencias usan one-hot por posición, histogramas o bigramas de índices. Algunas tareas de palabras piden inferir la letra final omitida. Las arquitecturas incluyen una capa afín con softmax y redes con una capa oculta ReLU o tanh. Las soluciones calculan manualmente pesos, sesgos, propagación, pérdida, gradientes y actualización.

La validación comprueba sintaxis, importaciones permitidas, integridad de los archivos, separación de familias, dimensiones, descenso de pérdida y acierto con ejemplos nuevos del mismo ejercicio. También comprueba que softmax produzca valores finitos con entradas extremas. El acierto de las soluciones de referencia en estos ejercicios sintéticos mide la calidad del dataset de prueba. El desempeño de Qwen y DeepSeek se medirá en el punto 5.

## Reproducir dentro de Ubuntu

```bash
python3 construir_dataset.py
python3 validar_dataset.py
```
