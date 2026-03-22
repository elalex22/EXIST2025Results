# readerEXIST2025.py

import os
import json
import sys
from collections import Counter
import pandas as pd

class EXISTReader:
    def __hardlabeling1(self, annotations):
        if not annotations: return "AMBIGUOUS"
        count = Counter(annotations).most_common()
        if not count: return "AMBIGUOUS"
        if len(count) == 1 and count[0][1] >= 1: return count[0][0]
        if count[0][1] > 3: return count[0][0]
        if len(count) >= 2 and count[0][1] <=3: return "AMBIGUOUS"
        return "AMBIGUOUS"

    def __hardlabeling2(self, annotations):
        if not annotations: return "AMBIGUOUS"
        count = Counter(annotations).most_common()
        if not count: return "AMBIGUOUS"
        if len(count) == 1 and count[0][1] >= 1: return count[0][0]
        if len(count) > 1 and count[0][1] > 2 and count[0][1] != count[1][1]:
            return count[0][0]
        return "AMBIGUOUS"

    def __hardlabeling3(self, annotations_list_of_lists):
        if not annotations_list_of_lists: return "AMBIGUOUS"
        
        valid_input = all(isinstance(anno_list, list) for anno_list in annotations_list_of_lists)
        if not valid_input:
            return "AMBIGUOUS"

        flat_list_of_all_labels_annotated = []
        for anno_list in annotations_list_of_lists:
            for label in anno_list:
                if label not in ["-", "UNKNOWN"]:
                    flat_list_of_all_labels_annotated.append(label)
        
        if not flat_list_of_all_labels_annotated:
            return "AMBIGUOUS"

        label_counts = Counter(flat_list_of_all_labels_annotated)
        final_labels = [label for label, count_val in label_counts.items() if count_val > 1] 
        
        if not final_labels:
            return "AMBIGUOUS"
        
        final_labels.sort()
        return final_labels

    def __init__(self, file_path, task_num_for_labels=1):
        self.file_path = file_path
        all_processed_entries = []

        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"ERROR Reader: Archivo de datos no encontrado en: {os.path.abspath(self.file_path)}")

        with open(self.file_path, 'r', encoding="UTF8") as mytrain:
            entries = json.load(mytrain)
            
            for entryid, entry_data in entries.items():
                current_entry_dict = {'id': entryid}
                split_value = entry_data.get('split')
                lang_info = "unknown" 

                if split_value and isinstance(split_value, str):
                    if "_" in split_value:
                        parts = split_value.split("_")
                        lang_info = parts[-1] 
                    else:
                        # print(f"WARN Reader: 'split' ('{split_value}') para ID '{entryid}' no contiene '_'. Idioma desconocido.")
                        pass # lang_info permanece "unknown"
                else:
                    # print(f"WARN Reader: Clave 'split' faltante o inválida para ID '{entryid}'. Saltando esta entrada.")
                    continue 

                current_entry_dict['lang'] = lang_info.lower()
                current_entry_dict['text'] = entry_data.get("tweet", entry_data.get("text", ""))

                # Obtener etiquetas crudas usando task_num_for_labels
                # Si la clave no existe, .get() devuelve una lista vacía []
                raw_labels_t1 = entry_data.get(f"labels_task{task_num_for_labels}_1", [])
                raw_labels_t2 = entry_data.get(f"labels_task{task_num_for_labels}_2", [])
                raw_labels_t3 = entry_data.get(f"labels_task{task_num_for_labels}_3", [])

                current_entry_dict['label1'] = self.__hardlabeling1(raw_labels_t1)
                current_entry_dict['label2'] = self.__hardlabeling2(raw_labels_t2)
                current_entry_dict['label3'] = self.__hardlabeling3(raw_labels_t3)
                
                if current_entry_dict['lang'] in ["es", "en"]:
                    all_processed_entries.append(current_entry_dict)
                elif lang_info != "unknown":
                    # print(f"WARN Reader: Idioma '{lang_info}' no reconocido para ID '{entryid}'. No se añadirá.")
                    pass # Ya se maneja si no es "es" o "en"
            
        if not all_processed_entries:
            print("WARN Reader: No se procesaron datos válidos. El DataFrame estará vacío.")
            self.dataframe = pd.DataFrame(columns=['id', 'lang', 'text', 'label1', 'label2', 'label3'])
        else:
            self.dataframe = pd.DataFrame(all_processed_entries)
            # Asegurar el orden de las columnas
            self.dataframe = self.dataframe[['id', 'lang', 'text', 'label1', 'label2', 'label3']]

    def get(self, lang="EN", subtask="1"):
        if self.dataframe.empty:
            # print(f"WARN EXISTReader.get: DataFrame está vacío. No hay datos para devolver para {lang}, {subtask}.")
            return pd.Series(dtype=str), pd.Series(dtype=str), pd.Series(dtype=object)

        df_lang_filtered = self.dataframe[self.dataframe["lang"] == lang.lower()]

        if df_lang_filtered.empty:
            # print(f"WARN EXISTReader.get: No hay datos para el idioma '{lang.lower()}' en el DataFrame.")
            return pd.Series(dtype=str), pd.Series(dtype=str), pd.Series(dtype=object)

        if subtask == "1":
            data_final = df_lang_filtered[df_lang_filtered["label1"].isin(["YES", "NO"])]
            if data_final.empty: print(f"WARN EXISTReader.get(subtask=1): No hay datos para '{lang}' después de filtrar label1.")
            return data_final["id"], data_final["text"], data_final["label1"]

        if subtask == "2":
            data_sexist = df_lang_filtered[df_lang_filtered["label1"] == "YES"]
            valid_intentions = ['JUDGEMENTAL', 'REPORTED', 'DIRECT']
            data_final = data_sexist[data_sexist["label2"].isin(valid_intentions)]
            if data_final.empty: print(f"WARN EXISTReader.get(subtask=2): No hay datos para '{lang}' después de los filtros.")
            return data_final["id"], data_final["text"], data_final["label2"]

        if subtask == "3":
            data_sexist = df_lang_filtered[df_lang_filtered["label1"] == "YES"] 
            data_final = data_sexist[data_sexist["label3"] != "AMBIGUOUS"]
            
            if data_final.empty:
                print(f"WARN EXISTReader.get(subtask=3): No hay datos para '{lang}' después de los filtros.")
                return pd.Series(dtype=str), pd.Series(dtype=str), pd.Series(dtype=object)
            
            return data_final["id"], data_final["text"], data_final["label3"]
        
        print(f"WARN EXISTReader.get: Subtask '{subtask}' no reconocido.")
        return pd.Series(dtype=str), pd.Series(dtype=str), pd.Series(dtype=object)


if __name__ == '__main__':
    # --- Bloque de Prueba ---
    # Ajusta esta ruta a la ubicación REAL de tu archivo de entrenamiento.
    train_file_path_test = "EXIST2025_training.json" # Asume que está en el mismo dir
    # O usa tu ruta absoluta:
    # train_file_path_test = "C:/Users/anava/Documents/CIENCIA DE DATOS/3er año/2DO CUATRI/LNR/Proyecto/EXIST 2025 Dataset V0.3/EXIST 2025 Tweets Dataset/training/EXIST2025_training.json"
    
    if not os.path.exists(train_file_path_test):
        print(f"ERROR en prueba: El archivo '{train_file_path_test}' no existe. Verifica la ruta en __main__.")
    else:
        print(f"Probando EXISTReader con el archivo: {os.path.abspath(train_file_path_test)}")
        # Para datos de tweets, el JSON usa claves como "labels_task1_1", por eso task_num_for_labels=1
        reader = EXISTReader(train_file_path_test, task_num_for_labels=1) 
        
        print(f"\nDataFrame Info: {len(reader.dataframe)} filas totales cargadas.")
        if not reader.dataframe.empty:
            print("Conteo de 'lang' en DataFrame:", reader.dataframe['lang'].value_counts().to_dict())
            # print("Primeras 5 filas del DataFrame:\n", reader.dataframe.head().to_string())


        print("\n--- Probando Subtask 1.3 (ES) ---")
        ids3, texts3, labels3 = reader.get(lang="ES", subtask="3")
        print(f"Subtask 1.3 ES: {len(ids3)} instancias encontradas.")
        if not ids3.empty: 
            print("Ejemplo labels3 (primeras 5):\n", labels3.head().tolist())
            # print("Ejemplo texts3 (primeras 5):\n", texts3.head().tolist())


        print("\n--- Probando Subtask 1.3 (EN) ---")
        ids3_en, texts3_en, labels3_en = reader.get(lang="EN", subtask="3")
        print(f"Subtask 1.3 EN: {len(ids3_en)} instancias encontradas.")
        if not ids3_en.empty: 
            print("Ejemplo labels3_en (primeras 5):\n", labels3_en.head().tolist())
            # print("Ejemplo texts3_en (primeras 5):\n", texts3_en.head().tolist())