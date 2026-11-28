# Punto 6. Agente local con caché de artefactos

En el punto 5 los cuatro modelos empataron en pass@1, pass@2 y pass@3. Se escogió `Tune_qwen2.5-coder-1.5b:latest` como desempate entre las versiones ajustadas. Qwen tuvo 0 fallos de importación y un tiempo medio de 27,564 s por respuesta frente a 2 fallos y 37,650 s de DeepSeek. La selección usa estos dos criterios secundarios en el empate de pass@k.

## Uso en la VM

La solicitud es un JSON con `tarea` en lenguaje natural, `entrenamiento` como lista de pares `entrada` y `clase`, y `consultas` como lista de entradas. `arquitectura` es opcional y fija los campos que se especifiquen. Los ejemplos incluyen texto y secuencias de IDs de 0 a 26. En secuencias, cero representa relleno. La red usa Python y NumPy.

```sh
python3 evidencias/punto_06/demostracion.py
python3 evidencias/punto_06/agente.py evidencias/punto_06/texto.json
python3 evidencias/punto_06/agente.py evidencias/punto_06/palabra.json
```

La demostración usa una carpeta nueva propia y verifica las dos rutas para cada caso. Para recuperar su salida, ejecuta `demostracion.py --mostrar RUTA/demostracion.json`. Las solicitudes individuales comparten la caché del agente y permiten cambiar la carpeta con `--cache`.

## Flujo

1. La firma SHA-256 incluye la tarea, la arquitectura solicitada, los ejemplos de entrenamiento, el modelo y la versión de la plantilla. Las consultas se pueden cambiar con la misma firma.
2. Si la firma existe, el agente verifica los hashes, carga el codificador y `pesos.npz` con `allow_pickle=False`, carga el módulo guardado y hace la inferencia. Esta ruta termina con cero llamadas a Ollama, cero síntesis y cero entrenamientos.
3. Si la firma es nueva, Ollama propone representación, activación, ancho, pasos y tasa dentro de un esquema JSON. El agente valida la propuesta y especializa un módulo Python a partir de la arquitectura y las funciones del taller. Inicializa la red, calcula softmax estable y entropía cruzada, aplica retropropagación y publica los archivos del modelo de forma atómica. Después carga los pesos persistidos y ejecuta las consultas.
4. Cada artefacto contiene `red_numpy.py`, `pesos.npz`, `metadata.json` y `propuesta_ollama.json`. Los metadatos incluyen la firma de la arquitectura resuelta, el codificador, las clases y el historial de pérdidas. La demostración verifica que las dos rutas den las mismas probabilidades, que los archivos queden intactos y que cambiar una consulta reutilice la firma.

La síntesis se implementó con una plantilla NumPy especializada según la propuesta del modelo. El modelo devuelve parámetros de arquitectura. Las verificaciones y el código de entrenamiento se ejecutan dentro de Ubuntu.

[Respuesta estructurada de Ollama](https://docs.ollama.com/capabilities/structured-outputs).
