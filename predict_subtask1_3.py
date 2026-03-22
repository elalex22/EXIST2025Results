# predict_subtask1_3.py

import os
import json
import traceback
import time
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from peft import PeftModel

# Asumiendo que estos archivos .py están en el mismo directorio o en una ruta accesible
from readerEXIST2025 import EXISTReader
from data_utils import clean_text_for_cased_models, tokenize_custom
from custom_datasets import CustomDataset # O SexismDatasetMultiLabel si así se llama y está adaptada

# --- CONFIGURACIÓN (AJUSTA ESTAS RUTAS Y PARÁMETROS) ---
# Archivo con las predicciones de Subtask 1.1 (YES/NO)
PATH_SUBTASK1_1_PREDICTIONS = "data/predictions_1.json"

# Archivo que contiene los TEXTOS originales de los tweets y su información de IDIOMA
PATH_ORIGINAL_TWEETS_JSON = "data/test/EXIST2025_test_clean.json"

# --- MODELO DE SUBTASK 1.3 A UTILIZAR (Ejemplo para Inglés BERT) ---
MODEL_S13_RUN_PATH = "models/runs_task1_3/bert-base-uncased_EN_full_seed2024_e3_lr2e-05/"
MODEL_S13_FILES_SUBDIR = "checkpoint-262" # O el nombre de tu subcarpeta de modelo
MODEL_S13_FULL_PATH = os.path.join(MODEL_S13_RUN_PATH, MODEL_S13_FILES_SUBDIR)
MODEL_S13_BASE_NAME = "bert-base-uncased" # Modelo base usado para entrenar el modelo S1.3
MODEL_S13_IS_LORA = False # True si el modelo S1.3 es LoRA
# --- FIN CONFIGURACIÓN DEL MODELO S1.3 ---

TARGET_LANG_SUBMISSION = "EN" 

MAX_SEQ_LEN = 128
SHOULD_DEMOJIZE_EMOJIS = False
# Configura esto según cómo se entrenó tu modelo para Subtask 1.3
USE_CUSTOM_TOKENIZER = False # Para bert-base-uncased, usualmente False.

# Etiquetas para Subtask 1.3 (las 5 categorías de sexismo)
SEXISM_CATEGORIES_S13 = [
    "IDEOLOGICAL-INEQUALITY", "STEREOTYPING-DOMINANCE",
    "MISOGYNY-NON-SEXUAL-VIOLENCE", "SEXUAL-VIOLENCE", "OBJECTIFICATION"
]
SEXISM_CATEGORIES_S13.sort() # Asegurar orden consistente para el MultiLabelBinarizer

# Etiquetas completas para el formato SOFT de Subtask 1.3
OFFICIAL_LABELS_S13_SOFT = ["NO"] + SEXISM_CATEGORIES_S13

TEAM_NAME = "BerTcelona"
SUBMISSION_RUN_ID_S13 = "EN_BERT_1" # ID para este run específico de S1.3

FINAL_SUBMISSION_OUTPUT_DIR = "C:/Users/anava/Documents/CIENCIA DE DATOS/3er año/2DO CUATRI/LNR/Proyecto/EXIST 2025 Dataset V0.3/EXIST 2025 Tweets Dataset/predictions_3" # Nueva carpeta
# --- FIN DE CONFIGURACIÓN ---

def load_tweets_with_lang_and_text(json_file_path):
    # (Esta función puede ser la misma que en predict_subtask1_2.py)
    print(f"Cargando todos los tweets desde: {json_file_path}")
    all_tweets_info = {} 
    try:
        reader = EXISTReader(json_file_path, task_num_for_labels=1) 
        df = reader.dataframe
        if df.empty: return all_tweets_info
        for _, row in df.iterrows():
            all_tweets_info[str(row['id'])] = {"text": str(row['text']), "lang": str(row['lang']).lower()}
        print(f"  {len(all_tweets_info)} tweets cargados con texto e idioma.")
    except Exception as e: print(f"  ERROR cargando textos: {e}"); traceback.print_exc()
    return all_tweets_info

def predict_sexism_categories(
    model_files_path: str, base_model_name: str, is_lora: bool,
    texts_to_predict_dict: dict, 
    tokenizer_config: dict, num_model_outputs: int, # Número de categorías de sexismo (5)
    device: torch.device
):
    """Carga un modelo S1.3 y predice las 5 probabilidades de categorías de sexismo."""
    print(f"\n  Cargando modelo S1.3. Es LoRA: {is_lora}. Ruta: {model_files_path}")
    try:
        try: tokenizer = AutoTokenizer.from_pretrained(model_files_path)
        except OSError: 
            tokenizer = AutoTokenizer.from_pretrained(base_model_name, 
                            add_prefix_space=("roberta" in base_model_name.lower() and tokenizer_config['useCustomTokenizer']))
        
        if is_lora:
            model_base = AutoModelForSequenceClassification.from_pretrained(
                base_model_name, num_labels=num_model_outputs, problem_type="multi_label_classification"
            )
            model = PeftModel.from_pretrained(model_base, model_files_path)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_files_path, num_labels=num_model_outputs, problem_type="multi_label_classification"
            )
        model.to(device); model.eval()
    except Exception as e: print(f"    ERROR cargando modelo S1.3: {e}"); traceback.print_exc(); return None

    ids_to_predict = list(texts_to_predict_dict.keys())
    texts_list = list(texts_to_predict_dict.values())
    
    texts_cleaned = [clean_text_for_cased_models(str(t), demojize_emojis=tokenizer_config['should_demojize_emojis']) for t in texts_list]
    if "uncased" in base_model_name.lower() and not tokenizer_config['useCustomTokenizer']:
        texts_cleaned = [t.lower() for t in texts_cleaned] # Pre-lowercase for uncased models if not using custom tokenizer that handles it

    if tokenizer_config['useCustomTokenizer']:
        input_for_dataset = [tokenize_custom(tc) for tc in texts_cleaned]
    else:
        input_for_dataset = texts_cleaned

    pred_dataset = CustomDataset(
        texts_or_pre_tokenized_texts=input_for_dataset, labels=None, ids=ids_to_predict, 
        tokenizer_hf=tokenizer, max_len=tokenizer_config['max_seq_len'], 
        is_pre_tokenized=tokenizer_config['useCustomTokenizer'], 
        problem_type="multi_label_classification" # Importante para el Dataset
    )
    if not pred_dataset or len(pred_dataset) == 0: print("    ERROR: Dataset de predicción S1.3 vacío."); return None

    temp_predict_output_dir = os.path.join(os.path.dirname(model_files_path) if os.path.dirname(model_files_path) else ".", 
                                           f"temp_predict_logs_s13_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(temp_predict_output_dir, exist_ok=True)
    pred_args = TrainingArguments(output_dir=temp_predict_output_dir, per_device_eval_batch_size=32, report_to="none")
    predictor_trainer = Trainer(model=model, args=pred_args, tokenizer=tokenizer)
    
    print(f"    Realizando predicciones S1.3 para {len(pred_dataset)} instancias...")
    predictions_output = predictor_trainer.predict(test_dataset=pred_dataset)
    logits = predictions_output.predictions # Shape: (num_instances, 5)
    
    # Aplicar sigmoid para obtener probabilidades para cada una de las 5 categorías
    probabilities = torch.sigmoid(torch.tensor(logits)).numpy() # Shape: (num_instances, 5)
    
    results = {id_val: probs for id_val, probs in zip(ids_to_predict, probabilities)}
    print(f"    Predicciones de probabilidades S1.3 completadas para {len(results)} instancias.")
    
    try:
        import shutil
        if os.path.exists(temp_predict_output_dir): shutil.rmtree(temp_predict_output_dir)
    except Exception as e_rm_temp: print(f"    WARN: No se pudo eliminar dir temporal {temp_predict_output_dir}: {e_rm_temp}")
    return results


def main():
    print(f"--- Iniciando Proceso de Predicción para Subtask 1.3 (SOLO {TARGET_LANG_SUBMISSION}) ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    all_original_tweets_info = load_tweets_with_lang_and_text(PATH_ORIGINAL_TWEETS_JSON)
    if not all_original_tweets_info: print("No se pudieron cargar los textos originales. Terminando."); return

    print(f"\nCargando predicciones de Subtask 1.1 desde: {PATH_SUBTASK1_1_PREDICTIONS}")
    try:
        with open(PATH_SUBTASK1_1_PREDICTIONS, 'r', encoding='utf-8') as f:
            subtask1_1_preds_list = json.load(f) 
    except Exception as e: print(f"  ERROR cargando Subtask 1.1: {e}"); traceback.print_exc(); return
    
    subtask1_1_verdicts = {str(p.get("id")): p.get("value") for p in subtask1_1_preds_list}
    print(f"  {len(subtask1_1_verdicts)} predicciones de Subtask 1.1 mapeadas.")

    target_lang_sexist_tweets_for_s13_prediction = {} 
    for tweet_id, info in all_original_tweets_info.items():
        if info["lang"] == TARGET_LANG_SUBMISSION.lower(): 
            if subtask1_1_verdicts.get(tweet_id) == "YES":
                target_lang_sexist_tweets_for_s13_prediction[tweet_id] = info["text"]
    
    print(f"  {len(target_lang_sexist_tweets_for_s13_prediction)} tweets en '{TARGET_LANG_SUBMISSION}' y 'YES' en S1.1 para predicción de S1.3.")
    
    # `label_encoder` para las 5 categorías de sexismo
    label_encoder_s13 = MultiLabelBinarizer(classes=SEXISM_CATEGORIES_S13)
    label_encoder_s13.fit_transform([[]]) # Fitear con una lista vacía solo para inicializar las clases

    s13_model_probabilities = {} # id -> array de 5 probabilidades
    if target_lang_sexist_tweets_for_s13_prediction: 
        tokenizer_params = {
            'useCustomTokenizer': USE_CUSTOM_TOKENIZER,
            'max_seq_len': MAX_SEQ_LEN,
            'should_demojize_emojis': SHOULD_DEMOJIZE_EMOJIS
        }
        s13_model_probabilities = predict_sexism_categories(
            model_files_path=MODEL_S13_FULL_PATH,
            base_model_name=MODEL_S13_BASE_NAME,
            is_lora=MODEL_S13_IS_LORA,
            texts_to_predict_dict=target_lang_sexist_tweets_for_s13_prediction,
            tokenizer_config=tokenizer_params,
            num_model_outputs=len(SEXISM_CATEGORIES_S13), # 5
            device=device
        )
        if s13_model_probabilities is None:
            print("ERROR: Falló la predicción de categorías S1.3. No se generarán archivos de submission."); return
    
    final_submission_list_s13_hard = []
    final_submission_list_s13_soft = []

    for tweet_id, info in all_original_tweets_info.items():
        if info["lang"] == TARGET_LANG_SUBMISSION.lower(): 
            s11_verdict = subtask1_1_verdicts.get(tweet_id)
            
            current_id_str = str(tweet_id)
            value_hard_s13 = ["NO"]
            value_soft_s13 = {label: 0.05 for label in OFFICIAL_LABELS_S13_SOFT} # Default bajo para todas
            value_soft_s13["NO"] = 0.95 # Default alto para NO

            if s11_verdict == "YES":
                # Obtener las probabilidades de las 5 categorías para este tweet
                current_probs_sexism_categories = s13_model_probabilities.get(current_id_str)
                
                if current_probs_sexism_categories is not None: # Si el modelo S1.3 dio predicción
                    # Para HARD submission
                    hard_preds_binarized_sexism = (current_probs_sexism_categories >= 0.5).astype(int)
                    if np.sum(hard_preds_binarized_sexism) > 0:
                        value_hard_s13 = list(label_encoder_s13.inverse_transform(hard_preds_binarized_sexism.reshape(1, -1))[0])
                    # else: value_hard_s13 permanece ["NO"]
                    
                    # Para SOFT submission
                    max_prob_among_sexism_categories = 0.0
                    for class_idx, class_name in enumerate(label_encoder_s13.classes_):
                        prob = float(current_probs_sexism_categories[class_idx])
                        value_soft_s13[class_name] = round(prob, 8)
                        if prob > max_prob_among_sexism_categories:
                            max_prob_among_sexism_categories = prob
                    value_soft_s13["NO"] = round(1.0 - max_prob_among_sexism_categories, 8)
                else:
                    # S1.1 fue YES, pero no hubo predicción de S1.3 (raro si estaba en la lista)
                    # Mantener value_hard_s13 como ["NO"] y value_soft_s13 con P(NO) alta
                    print(f"  WARN: Tweet {TARGET_LANG_SUBMISSION} {current_id_str} (YES en S1.1) no tuvo predicción S1.3. Usando 'NO' y P(NO) alta.")
            
            final_submission_list_s13_hard.append({
                "test_case": "EXIST2025", "id": current_id_str, "value": value_hard_s13
            })
            final_submission_list_s13_soft.append({
                "test_case": "EXIST2025", "id": current_id_str, "value": value_soft_s13
            })

    os.makedirs(FINAL_SUBMISSION_OUTPUT_DIR, exist_ok=True)
    
    submission_filename_hard = f"task1_3_hard_{TEAM_NAME}_{SUBMISSION_RUN_ID_S13}.json"
    submission_filename_soft = f"task1_3_soft_{TEAM_NAME}_{SUBMISSION_RUN_ID_S13}.json"
    
    path_hard = os.path.join(FINAL_SUBMISSION_OUTPUT_DIR, submission_filename_hard)
    path_soft = os.path.join(FINAL_SUBMISSION_OUTPUT_DIR, submission_filename_soft)

    final_submission_list_s13_hard.sort(key=lambda x: int(x['id']) if x['id'].isdigit() else x['id'])
    final_submission_list_s13_soft.sort(key=lambda x: int(x['id']) if x['id'].isdigit() else x['id'])

    with open(path_hard, 'w', encoding='utf-8') as f: json.dump(final_submission_list_s13_hard, f, ensure_ascii=False, indent=2)
    print(f"\nArchivo de submission HARD S1.3 ({TARGET_LANG_SUBMISSION}) guardado en: {os.path.abspath(path_hard)}")
    
    with open(path_soft, 'w', encoding='utf-8') as f: json.dump(final_submission_list_s13_soft, f, ensure_ascii=False, indent=2)
    print(f"Archivo de submission SOFT S1.3 ({TARGET_LANG_SUBMISSION}) guardado en: {os.path.abspath(path_soft)}")
    
    print(f"  Total de entradas en archivos de submission: {len(final_submission_list_s13_hard)}")
    print(f"--- Proceso de Predicción para Subtask 1.3 (SOLO {TARGET_LANG_SUBMISSION}) Finalizado ---")

if __name__ == "__main__":
    if not os.path.exists(PATH_SUBTASK1_1_PREDICTIONS):
        print(f"ERROR CRÍTICO: Archivo S1.1 preds NO encontrado: {os.path.abspath(PATH_SUBTASK1_1_PREDICTIONS)}"); exit()
    if not os.path.exists(PATH_ORIGINAL_TWEETS_JSON):
        print(f"ERROR CRÍTICO: Archivo de textos originales NO encontrado: {os.path.abspath(PATH_ORIGINAL_TWEETS_JSON)}"); exit()
    if not os.path.exists(MODEL_S13_RUN_PATH): 
         print(f"ERROR CRÍTICO: El dir del run del modelo S1.3 NO encontrado: {os.path.abspath(MODEL_S13_RUN_PATH)}"); exit()
    if not os.path.exists(MODEL_S13_FULL_PATH): 
        print(f"ERROR CRÍTICO: Ruta a archivos del modelo S1.3 NO encontrada: {os.path.abspath(MODEL_S13_FULL_PATH)}"); exit()
        
    main()