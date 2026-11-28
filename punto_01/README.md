# 01 · Máquina virtual

`DeepLearning-CESMAG` se configuró en VirtualBox con **4096 MB de RAM, 3 vCPU y 60 GB de disco**. La VM usa Ubuntu Server 24.04.5 LTS en ARM64. Linux informó 3,8 GiB de RAM visible y una partición raíz de 58 GB en el disco virtual.

Se verificaron Python 3.12.3, NumPy 1.26.4 y Ollama 0.40.19. Los registros originales muestran `free -h`, `nproc`, `df -h`, `lsblk` y el estado de Ollama.

- [Antes de la inferencia](recursos_antes.txt)
- [Durante la inferencia con Qwen](recursos_durante.txt)
