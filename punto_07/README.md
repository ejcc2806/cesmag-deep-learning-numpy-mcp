# Punto 7. Síntesis y ejecución de redes NumPy mediante MCP

La demostración conecta a GPT-6 en Codex con Ubuntu mediante un cliente de terminal. El cliente traduce las operaciones solicitadas por Codex a mensajes MCP JSON-RPC y lanza el servidor por `stdio`. El servidor expone tres recursos de contexto y tres herramientas. GPT leyó los recursos mediante el protocolo, escribió los módulos de las dos redes y ordenó cada operación desde Codex. El cliente y el servidor se pueden ejecutar localmente y el servidor se puede conectar a otro cliente MCP que admita `stdio`.

```mermaid
sequenceDiagram
    participant GPT as GPT-6 en Codex
    participant Cliente as Cliente de terminal
    participant Servidor as Servidor MCP en Ubuntu
    GPT->>Cliente: Descubrir y leer
    Cliente->>Servidor: resources/list, tools/list, resources/read
    Servidor-->>Cliente: Contrato, datos y herramientas
    GPT->>Cliente: Enviar código, entrenar e inferir
    Cliente->>Servidor: tools/call por stdio
    Servidor-->>Cliente: Código, pesos, métricas y predicciones
```

Los datos son los mismos del punto 6. Se conservan la representación, activación, ancho, número de actualizaciones, tasa y semilla. En estas redes GPT usó inicialización He para ReLU e inicialización Glorot para tanh. La arquitectura del punto 6 provino de la propuesta de Qwen y el punto 7 parte de dos módulos de código escritos por GPT. Las herramientas separan persistencia, entrenamiento e inferencia. El ejecutor valida sintaxis y las importaciones admitidas, aplica límites de tiempo y memoria, comprueba valores y dimensiones de los arrays y verifica hashes antes de leer los pesos con `allow_pickle=False`.

## Demostración reproducible

En la VM, entra a `~/evidencias/punto_07`. Usa un identificador nuevo en `--corrida` para cada entrenamiento. El cliente mide el tiempo de las herramientas locales. La sesión de ChatGPT usada para escribir el código no produce una factura de API ni un registro de latencia independiente para esa etapa.

```sh
python3 cliente.py --corrida prueba descubrir
python3 cliente.py --corrida prueba leer contrato
python3 cliente.py --corrida prueba leer texto
python3 cliente.py --corrida prueba leer palabra
python3 cliente.py --corrida prueba guardar texto soluciones/texto.py
python3 cliente.py --corrida prueba entrenar texto
python3 cliente.py --corrida prueba inferir texto
python3 cliente.py --corrida prueba guardar palabra soluciones/palabra.py
python3 cliente.py --corrida prueba entrenar palabra
python3 cliente.py --corrida prueba inferir palabra
python3 evidencia.py resultados/prueba
```

Cada llamada registra las solicitudes y respuestas reales en `traza_mcp.jsonl`. El resumen verifica el orden de las herramientas, los hashes, las predicciones y la exactitud. Los archivos `red_gpt.py`, `modelo/pesos.npz`, `modelo/metadata.json`, `inferencias.json` y `resumen.json` quedan en `resultados/prueba`. La carpeta `evidencia` del ZIP contiene la lectura MCP inicial realizada por GPT desde Codex antes de escribir las redes.

[Especificación MCP 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) · [Transporte stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
