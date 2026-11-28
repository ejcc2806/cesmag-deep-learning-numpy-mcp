# Resultados del punto 5

La corrida en Ubuntu `DeepLearning-CESMAG` registró **80 de 80 generaciones**. Se probaron cuatro modelos con los mismos cuatro requerimientos reservados del punto 3 y cinco semillas por requerimiento. Los casos incluyeron clasificación de textos audiovisuales y cartográficos, predicción de letras omitidas y clasificación de palabras numéricamente codificadas.

| Modelo | Aprobadas | pass@1 | pass@2 | pass@3 | Fallos de importación | Salidas que alcanzaron el límite | Tiempo medio por generación |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Coder 1.5B base | 0/20 | 0,00 % | 0,00 % | 0,00 % | 16 | 2 | 21,779 s |
| Tune_qwen2.5-coder-1.5b | 0/20 | 0,00 % | 0,00 % | 0,00 % | 0 | 8 | 27,564 s |
| DeepSeek-Coder 1.3B base | 0/20 | 0,00 % | 0,00 % | 0,00 % | 17 | 2 | 33,728 s |
| Tune_deepseek-coder-1.3b | 0/20 | 0,00 % | 0,00 % | 0,00 % | 2 | 4 | 37,650 s |

El cambio en pass@1, pass@2 y pass@3 fue de **0 puntos porcentuales** en ambas familias. El número de intentos cuyo primer fallo fue una importación fuera del perfil permitido bajó de **33/40** en las bases a **2/40** en las versiones ajustadas. En los ajustados se registraron errores de sintaxis, interfaz, carga, dimensiones y entrenamiento. En todas las variantes hubo salidas que alcanzaron el límite común de 1400 tokens. La comparación se limita a los cuatro casos, las cinco muestras y los parámetros de esta corrida.

La autoprueba aprobó **4/4 referencias NumPy** y verificó el rechazo de una importación de PyTorch en cada caso. Se observó, por ejemplo, una respuesta de Qwen base con `torch` y otra con `sklearn.feature_extraction.text`. Un intento de Qwen ajustado produjo `TypeError: unhashable type: 'list'` durante la codificación.

Para cada combinación de modelo y caso, se usaron cinco muestras y ninguna aprobó. Para (k=1,2,3), la estimación es `1 - C(5,k)/C(5,k) = 0`. El promedio de los cuatro casos, y el promedio en cada uno de los dos dominios, es cero para los cuatro modelos. La etapa registrada indica el primer punto de fallo.

En Ubuntu quedaron los 80 JSON individuales y los archivos `configuracion.json`, `resumen.json` y `por_prompt.csv` bajo `~/evidencias/punto_05/resultados/`. El CSV de este paquete reproduce los valores verificados en la consola de la VM.

Método de estimación: Chen et al. (2021), https://arxiv.org/abs/2107.03374.
