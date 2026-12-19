# Red neuronal desde cero

Laboratorio interactivo en español para entender, tocando los números:

- qué calcula una neurona artificial;
- cómo una red pequeña clasifica puntos;
- qué hacen el error, el gradiente y la retropropagación;
- en qué se diferencia entrenar de inferir;
- cómo se pasa de una red pequeña a un LLM que predice el siguiente token;
- por qué modelo, arnés y producto no son lo mismo;
- qué evidencia haría falta para hablar de conciencia en una máquina.

Todo el entrenamiento ocurre localmente en el navegador. No hay dependencias, claves ni llamadas a APIs.

## Ejecutar en local

Abre `index.html` en el navegador o sirve la carpeta con cualquier servidor estático:

```bash
python3 -m http.server 8000
```

## Pruebas

```bash
node tests.mjs
```

Las pruebas comprueban la activación, el softmax y que la red reduce el error y aprende los problemas de ejemplo.
