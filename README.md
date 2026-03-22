# EXIST 2025: Sexism Detection (Team BerTcelona) 🚀

Este repositorio contiene los scripts de inferencia desarrollados para la competición **EXIST 2025**, centrados en la clasificación de sexismo en tweets utilizando modelos de lenguaje **BERT** (uncased/cased).

## 📋 Subtareas del Proyecto
* **Subtask 1.2 (Intention)**: Clasificación de la intención comunicativa (DIRECT, REPORTED, JUDGEMENTAL).
* **Subtask 1.3 (Category)**: Identificación de categorías de sexismo (Violencia, Objetificación, etc.) con salidas en formato Hard y Soft.

## 📂 Estructura del Proyecto
El código ha sido refactorizado para utilizar **rutas relativas**, facilitando su ejecución en diferentes entornos:

* `data/`: Directorio que contiene los subdirectorios `training/`, `dev/` y `test/`, además de las predicciones de la Subtask 1.1 en formato JSON.
* `models/`: Directorio local (ignorado por Git) destinado a almacenar los pesos de los modelos entrenados (ej. `checkpoint-262`).
* `predict_subtask1_2.py` / `predict_subtask1_3.py`: Scripts principales de inferencia.
* `readerEXIST2025.py`, `data_utils.py`, `custom_datasets.py`: Scripts de soporte para procesamiento de datos.

## 🛠️ Requisitos
Es necesario instalar las siguientes dependencias:
```bash
pip install transformers peft torch scikit-learn pandas numpy