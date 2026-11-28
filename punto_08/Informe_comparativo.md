# Punto 8. Agente local frente a GPT mediante MCP

**Deep Learning · Ingeniería de Sistemas · Universidad CESMAG**  
**Edwin Jaiver Cortés Cerón**

## 1. Diseño de la comparación

Se comparó el agente local con `Tune_qwen2.5-coder-1.5b` del punto 6 y el flujo con GPT-6, cliente de terminal y servidor MCP del punto 7. Se verificó por SHA-256 que los dos flujos usaron el mismo archivo de solicitud para cada dominio. Cada tarea tuvo 12 ejemplos etiquetados, tres clases y seis consultas de prueba. En ambos casos se usaron 16 neuronas ocultas, 300 actualizaciones por lotes, tasa de aprendizaje 0,25 y semilla 642. La VM tenía tres vCPU y 4 GB de RAM asignados.

En el agente local, Qwen propuso una arquitectura en JSON y el agente la convirtió en un módulo NumPy. En el flujo MCP, GPT escribió los módulos después de leer el contrato y los casos mediante el cliente de terminal. El servidor realizó la persistencia, el entrenamiento y la inferencia mediante tres herramientas. Se usó el transporte local `stdio`, basado en mensajes JSON-RPC entre procesos. [Especificación del transporte MCP](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports).

## 2. Exactitud, rigor matemático y código

| Tarea | Representación y activación | Aciertos P6 | Aciertos P7 | Pérdida P6 inicial → final | Pérdida P7 inicial → final |
|---|---|---:|---:|---:|---:|
| Clasificación de textos | TF-IDF y ReLU | 6/6 | 6/6 | 1,102771 → 0,005267 | 1,142902 → 0,004723 |
| Palabras codificadas | One-hot posicional y tanh | 6/6 | 6/6 | 1,085805 → 0,004516 | 1,104728 → 0,003762 |

La auditoría cargó los cuatro pares de código y pesos después de verificar su integridad. Comprobó las dimensiones de entrada y salida, las importaciones, las 301 pérdidas finitas de cada entrenamiento y la normalización de las probabilidades. Probó logits alrededor de ±10.000 y comprobó en los cuatro casos que las probabilidades siguieran siendo finitas, sumaran uno y conservaran la clase de mayor logit.

Las dos implementaciones calculan la entropía cruzada con logits desplazados por el máximo. Para un lote de tamaño (n), la derivada en la salida softmax es ((P-Y)/n), con (Y) en representación one-hot. La señal se propaga por la segunda matriz de pesos y se multiplica por la derivada de la activación oculta. P6 reutiliza una plantilla con ramas para los codificadores y las activaciones, lo cual centraliza la matemática. P7 genera funciones específicas para cada tarea con log-softmax explícito y usa inicialización He en ReLU y Glorot en tanh. Esa especialización simplifica la lectura de cada red y repite parte del entrenamiento entre módulos.

P7 obtuvo una pérdida de entrenamiento ligeramente menor en ambos casos. En las 12 consultas de prueba hubo empate. La inicialización varió, de modo que las diferencias de pérdida no se pueden atribuir solamente al modelo que diseñó la red. El conjunto pequeño y sintético limita la generalización de la comparación.

## 3. Latencia y consumo computacional

### Tiempos de las demostraciones originales

| Tarea | P6, tarea nueva de extremo a extremo | P6, repetición dentro del proceso | P7, suma de las tres herramientas locales |
|---|---:|---:|---:|
| Textos | 2,9484 s | 0,0013 s | 0,1202 s |
| Palabras codificadas | 3,0575 s | 0,0013 s | 0,1186 s |

Los tiempos de P6 para tareas nuevas incluyen diseño con Ollama, generación de código, entrenamiento, persistencia e inferencia. El cronómetro de las herramientas P7 cubre las operaciones del servidor. Durante la demostración P7 transcurrieron aproximadamente **159 segundos** desde la primera lectura MCP de contexto hasta la última inferencia de las dos tareas. Se calcularon a partir de las trazas UTC observadas en el Mac y Ubuntu. Esa duración incluye la elaboración y el traslado del código y la secuencia manual de comandos. Se mantiene aparte al comparar latencia, pues la latencia exclusiva de GPT y el tiempo de orquestación manual no se instrumentaron por separado.

### Inferencia desde pesos guardados con el mismo punto de partida

En la auditoría se abrió un proceso nuevo por intento, se cargaron los pesos y se clasificaron las seis consultas. Se hicieron cinco repeticiones por flujo y por dominio. Las medidas de CPU son medianas de tiempo de usuario y sistema de los procesos locales. RSS es el máximo tamaño residente de un proceso del flujo en las cinco repeticiones, según los contadores de Linux.

| Tarea | Flujo | Latencia mediana | CPU mediana | RSS máximo de un proceso |
|---|---|---:|---:|---:|
| Textos | P6 con caché | 46,8 ms | 39,1 ms | 34,4 MiB |
| Textos | P7 con MCP | 71,2 ms | 68,5 ms | 33,4 MiB |
| Palabras codificadas | P6 con caché | 47,2 ms | 39,4 ms | 34,3 MiB |
| Palabras codificadas | P7 con MCP | 72,2 ms | 69,4 ms | 33,6 MiB |

P6 obtuvo una latencia mediana menor con pesos existentes en los dos dominios. Esta medición de P7 incluye lanzar el cliente, el servidor y el ejecutor NumPy por invocación. Captura el costo de esa implementación y su arranque de procesos. Los tiempos dentro del proceso de P6 de la tabla anterior usan otro punto de partida.

Al diseñar una tarea nueva en P6, el proceso hijo de Ollama alcanzó **1310,6 MiB** en texto y **1312,5 MiB** en palabras, medidos por muestreo de RSS en Ubuntu. Esta cifra corresponde al proceso que carga Qwen y se mantiene aparte de los RSS de inferencia. En P7, la memoria y el tiempo del modelo GPT remoto quedaron fuera de la medición de la VM. El consumo energético y la memoria total simultánea del flujo quedaron fuera del experimento.

## 4. Costos de API, conectividad y privacidad

| Criterio | P6, agente local ajustado | P7, GPT con servidor MCP |
|---|---|---|
| Costos observados | Ollama y NumPy se ejecutaron en la VM, con cero llamadas a una API facturable en la demostración. Usan CPU, RAM y electricidad del equipo. | La generación se hizo en la sesión de GPT en Codex. El laboratorio registró cero llamadas a la API de OpenAI y no asignó un precio por caso a esa sesión. |
| Si se automatiza por API | El planificador local puede seguir operando con el modelo y artefactos instalados. | El costo por caso incluiría los tokens de entrada y salida a sus tarifas, más los cargos de funciones que apliquen. ChatGPT y la API se facturan por separado. [Facturación OpenAI](https://help.openai.com/en/articles/9039756-managing-billing-for-chatgpt-and-the-api-platform) · [Precios de API](https://openai.com/api/pricing/). |
| Conectividad | Ollama se usó por loopback y la inferencia de caché leyó archivos locales. Tras instalar el modelo, ambas rutas pueden operar en la VM con conectividad externa deshabilitada. | La consulta a GPT en Codex requiere conectividad al servicio. Una vez disponibles el código y los pesos, el cliente, el servidor y las herramientas por `stdio` funcionan localmente. |
| Privacidad | Los ejemplos, el entrenamiento, los pesos y las consultas quedaron en Ubuntu. El agente envió a su Ollama local la descripción y los conteos que necesitaba para proponer la arquitectura. | GPT recibió el contrato y los casos sintéticos durante la sesión. El entrenamiento y la inferencia fueron locales. La traza guarda los datos que pasan por el cliente MCP y el código de la red. Con datos reales, el contexto remoto y las trazas serían superficies que requieren control de acceso. |

Para estimar un despliegue con API, la parte variable por tokens es ((T_{entrada}P_{entrada}+T_{salida}P_{salida})/10^6) si las tarifas (P) se expresan por millón. En este taller no hubo contadores de tokens facturados para GPT, así que el informe conserva el costo por API como una proyección metodológica. [Precios de API](https://openai.com/api/pricing/).

## 5. Conclusión

En las tareas medidas, los dos flujos generaron redes NumPy estables y alcanzaron la misma exactitud de 12/12. El agente local fue más rápido al reutilizar pesos y permitió conservar datos y planificación en la VM. Diseñar una tarea nueva con Qwen implicó cargar aproximadamente 1,28 GiB en el proceso del modelo. El flujo MCP ofreció una traza explícita de lectura, persistencia, entrenamiento e inferencia, y permitió generar módulos específicos con GPT mientras las operaciones NumPy se ejecutaban en Ubuntu. El resultado depende de la caché, de qué etapas se cronometren y del límite de las 12 consultas sintéticas.

## 6. Reproducción y evidencia

En Ubuntu, `python3 ~/evidencias/punto_08/comparar.py` vuelve a ejecutar la auditoría de los artefactos de los puntos 6 y 7. La opción `--mostrar` imprime el resultado guardado sin volver a entrenar. La evidencia original, con las 20 muestras de inferencia, dos arranques del flujo local y los controles, está en `~/evidencias/punto_08/resultados/comparacion.json` y en `~/evidencias/CESMAG_Punto_08_Evidencias.zip`.
