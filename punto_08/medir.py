"""Ejecuta una ruta en un proceso nuevo y devuelve sus contadores Linux."""

import json
from pathlib import Path
import resource
import sys


def forbid_planner(*args):
    raise AssertionError("La reutilización de pesos no debe llamar a Ollama")


def main():
    route, case, root, folder = sys.argv[1:]
    root, folder = Path(root), Path(folder)
    if route in ("p6_nueva", "p6_cache"):
        sys.path.insert(0, str(root / "punto_06"))
        from agente import solve
        request = json.loads((root / "punto_06" / f"{case}.json").read_text())
        if route == "p6_cache":
            outcome = solve(request, folder, planner=forbid_planner)
        else:
            outcome = solve(request, folder)
        expected_route = "cache_miss" if route == "p6_nueva" else "cache_hit"
        if outcome["ruta"] != expected_route:
            raise ValueError("El estado de la caché no corresponde a la medición")
    else:
        sys.path.insert(0, str(root / "punto_07"))
        from cliente import Client
        client = Client(folder)
        try:
            client.start()
            resp = client.call("tools/call", {"name": "inferir", "arguments": {"caso": case}})
            if resp.get("isError"):
                raise ValueError(resp["content"][0]["text"])
            outcome = resp["structuredContent"]
        finally:
            client.close()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = usage.ru_utime + usage.ru_stime + children.ru_utime + children.ru_stime
    print(json.dumps({"clases": [r["clase"] for r in outcome["predicciones"]],
                      "cpu_segundos": round(cpu, 6),
                      "rss_max_proceso_kib": max(usage.ru_maxrss, children.ru_maxrss),
                      "detalle": outcome}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
