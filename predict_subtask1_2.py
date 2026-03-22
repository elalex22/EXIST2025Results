# predict_subtask1_2.py
import time
import numpy as np
import os
import json
import traceback
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from peft import PeftModel

from readerEXIST2025 import EXISTReader
from data_utils import clean_text_for_cased_models, tokenize_custom
from custom_datasets import CustomDataset 

# --- CONFIGURACIÓN (AJUSTA ESTAS RUTAS Y PARÁMETROS) ---
# Archivo con las predicciones de Subtask 1.1 (YES/NO)
PATH_SUBTASK1_1_PREDICTIONS = "data/predictions_1.json"

# Archivo que contiene los TEXTOS originales de los tweets y su información de IDIOMA
PATH_ORIGINAL_TWEETS_JSON = "data/test/EXIST2025_test_clean.json"

# --- SECCIÓN A MODIFICAR PARA EL MODELO EN INGLÉS ---
# Cuando me pases los detalles del modelo en inglés, los actualizaremos aquí.
# Por ahora, dejo placeholders o la configuración anterior.
MODEL_S13_RUN_PATH = "models/runs_task1_3/bert-base-uncased_EN_full_seed2024_e3_lr2e-05/"
MODEL_TO_USE_FILES_SUBDIR = "checkpoint-262"    # Placeholder - ¡ACTUALIZAR si es diferente!
MODEL_TO_USE_FULL_PATH = os.path.join(MODEL_TO_USE_RUN_PATH, MODEL_TO_USE_FILES_SUBDIR)
MODEL_TO_USE_BASE_NAME = "bert-base-uncased"             # Placeholder - ¡ACTUALIZAR si es otro BERT o RoBERTa en inglés!
MODEL_TO_USE_IS_LORA = False                             # Placeholder - ¡ACTUALIZAR!
# --- FIN SECCIÓN A MODIFICAR ---

TARGET_LANG_SUBMISSION = "EN" # <--- CAMBIADO A INGLÉS

MAX_SEQ_LEN = 128
SHOULD_DEMOJIZE_EMOJIS = False
# Configura esto según cómo se entrenó tu modelo EN INGLÉS para Subtask 1.2
USE_CUSTOM_TOKENIZER = False # BERT uncased no necesita add_prefix_space, y usualmente se usa sin pre-tokenización custom
                             # Si tu modelo en inglés es RoBERTa y usaste pre-tokenización, pon True.
SUBTASK1_2_INTENTION_LABELS = ["DIRECT", "REPORTED", "JUDGEMENTAL"] 

TEAM_NAME = "BerTcelona"
# CAMBIA EL RUN ID SI ESTE ES UN RUN DIFERENTE PARA EL SUBMISSION (e.g., "2" o "3")
# O mantén "1" si es el primer run para el contexto INGLÉS.
SUBMISSION_RUN_ID = "2_EN" # Añadido _EN para distinguirlo del de español

FINAL_SUBMISSION_OUTPUT_DIR = "C:/Users/anava/Documents/CIENCIA DE DATOS/3er año/2DO CUATRI/LNR/Proyecto/EXIST 2025 Dataset V0.3/EXIST 2025 Tweets Dataset/predictions_2"
# --- FIN DE CONFIGURACIÓN ---

def load_tweets_with_lang_and_text(json_file_path):
    print(f"Cargando todos los tweets desde: {json_file_path}")
    all_tweets_info = {} 
    try:
        reader = EXISTReader(json_file_path, task_num_for_labels=1) 
        df = reader.dataframe
        if df.empty:
            print(f"  WARN: El DataFrame cargado por EXISTReader está vacío para {json_file_path}")
            return all_tweets_info
            
        for index, row in df.iterrows():
            all_tweets_info[str(row['id'])] = {"text": str(row['text']), "lang": str(row['lang']).lower()}
        print(f"  {len(all_tweets_info)} tweets cargados con texto e idioma.")
    except Exception as e:
        print(f"  ERROR cargando o procesando textos originales: {e}")
        traceback.print_exc()
    return all_tweets_info

def predict_intentions(
    model_files_path: str, base_model_name: str, is_lora: bool,
    texts_to_predict_dict: dict, 
    tokenizer_config: dict, label_names: list, device: torch.device
):
    print(f"\n  Cargando modelo para predicción de intención. Es LoRA: {is_lora}. Ruta: {model_files_path}")
    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_files_path)
        except OSError:
            # Para BERT uncased, add_prefix_space no es un argumento común como para RoBERTa
            if "roberta" in base_model_name.lower() and tokenizer_config['useCustomTokenizer']:
                 tokenizer = AutoTokenizer.from_pretrained(base_model_name, add_prefix_space=True)
            else:
                tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        
        num_model_labels = len(label_names)
        # Lógica de carga ajustada: si no es LoRA, model_files_path ES el modelo preentrenado
        if is_lora:
            model_base = AutoModelForSequenceClassification.from_pretrained(
                base_model_name, num_labels=num_model_labels, problem_type="single_label_classification"
            )
            model = PeftModel.from_pretrained(model_base, model_files_path)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_files_path, num_labels=num_model_labels, problem_type="single_label_classification"
            )
        model.to(device); model.eval()
    except Exception as e: print(f"    ERROR cargando modelo: {e}"); traceback.print_exc(); return None

    ids_to_predict = list(texts_to_predict_dict.keys())
    texts_list = list(texts_to_predict_dict.values())
    
    texts_cleaned = [clean_text_for_cased_models(str(t), demojize_emojis=tokenizer_config['should_demojize_emojis']) for t in texts_list]
    # Para modelos 'uncased' como bert-base-uncased, el texto debería estar en minúsculas ANTES de la tokenización de HF
    # si useCustomTokenizer es False. Si es True, el tokenizador de HF lo manejará.
    # Si MODEL_TO_USE_BASE_NAME es uncased, y useCustomTokenizer es False, considera añadir .lower() aquí:
    # if "uncased" in base_model_name.lower() and not tokenizer_config['useCustomTokenizer']:
    #     texts_cleaned = [t.lower() for t in texts_cleaned]

    if tokenizer_config['useCustomTokenizer']:
        input_for_dataset = [tokenize_custom(tc) for tc in texts_cleaned]
    else:
        input_for_dataset = texts_cleaned

    pred_dataset = CustomDataset(
        texts_or_pre_tokenized_texts=input_for_dataset, labels=None, ids=ids_to_predict, 
        tokenizer_hf=tokenizer, max_len=tokenizer_config['max_seq_len'], 
        is_pre_tokenized=tokenizer_config['useCustomTokenizer'], problem_type="single_label_classification"
    )
    if not pred_dataset or len(pred_dataset) == 0: print("    ERROR: Dataset de predicción vacío."); return None

    temp_predict_output_dir = os.path.join(os.path.dirname(model_files_path) if os.path.dirname(model_files_path) else ".", 
                                           f"temp_predict_logs_s12_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(temp_predict_output_dir, exist_ok=True)
    pred_args = TrainingArguments(output_dir=temp_predict_output_dir, per_device_eval_batch_size=32, report_to="none")
    predictor_trainer = Trainer(model=model, args=pred_args, tokenizer=tokenizer)
    
    print(f"    Realizando predicciones de intención para {len(pred_dataset)} instancias...")
    predictions_output = predictor_trainer.predict(test_dataset=pred_dataset)
    logits = predictions_output.predictions 
    predicted_label_indices = np.argmax(logits, axis=1)
    predicted_label_names = [label_names[idx] for idx in predicted_label_indices]
    
    results = {id_val: label_name for id_val, label_name in zip(ids_to_predict, predicted_label_names)}
    print(f"    Predicciones de intención completadas para {len(results)} instancias.")
    
    try:
        import shutil
        if os.path.exists(temp_predict_output_dir): shutil.rmtree(temp_predict_output_dir)
    except Exception as e_rm_temp: print(f"    WARN: No se pudo eliminar dir temporal {temp_predict_output_dir}: {e_rm_temp}")
    return results

def main():
    print(f"--- Iniciando Proceso de Predicción para Subtask 1.2 (SOLO {TARGET_LANG_SUBMISSION}) ---")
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

    target_lang_sexist_tweets_for_s12_prediction = {} 
    for tweet_id, info in all_original_tweets_info.items():
        if info["lang"] == TARGET_LANG_SUBMISSION.lower(): 
            if subtask1_1_verdicts.get(tweet_id) == "YES":
                target_lang_sexist_tweets_for_s12_prediction[tweet_id] = info["text"]
    
    print(f"  {len(target_lang_sexist_tweets_for_s12_prediction)} tweets en '{TARGET_LANG_SUBMISSION}' y 'YES' en S1.1 para predicción de S1.2.")
    
    intentions_predicted = {}
    if target_lang_sexist_tweets_for_s12_prediction: 
        tokenizer_params = {
            'useCustomTokenizer': USE_CUSTOM_TOKENIZER,
            'max_seq_len': MAX_SEQ_LEN,
            'should_demojize_emojis': SHOULD_DEMOJIZE_EMOJIS
        }
        intentions_predicted = predict_intentions(
            model_files_path=MODEL_TO_USE_FULL_PATH,
            base_model_name=MODEL_TO_USE_BASE_NAME,
            is_lora=MODEL_TO_USE_IS_LORA,
            texts_to_predict_dict=target_lang_sexist_tweets_for_s12_prediction,
            tokenizer_config=tokenizer_params,
            label_names=SUBTASK1_2_INTENTION_LABELS,
            device=device
        )
        if intentions_predicted is None:
            print("ERROR: Falló la predicción de intenciones. No se generará archivo de submission."); return
    
    final_submission_list_s12 = []
    for tweet_id, info in all_original_tweets_info.items():
        if info["lang"] == TARGET_LANG_SUBMISSION.lower(): 
            s11_verdict = subtask1_1_verdicts.get(tweet_id)
            value_for_s12 = "NO" 
            if s11_verdict == "YES":
                predicted_intention = intentions_predicted.get(tweet_id)
                if predicted_intention:
                    value_for_s12 = predicted_intention
                else:
                    # print(f"  WARN: Tweet {TARGET_LANG_SUBMISSION} {tweet_id} (YES en S1.1) no tuvo predicción S1.2 válida. Usando 'DIRECT' como default.")
                    value_for_s12 = "DIRECT" # Fallback
            
            final_submission_list_s12.append({
                "test_case": "EXIST2025", "id": tweet_id, "value": value_for_s12
            })

    os.makedirs(FINAL_SUBMISSION_OUTPUT_DIR, exist_ok=True)
    submission_filename = f"task1_2_hard_{TEAM_NAME}_{SUBMISSION_RUN_ID}.json" # Incluye el idioma en el nombre del run_id
    final_submission_file_path = os.path.join(FINAL_SUBMISSION_OUTPUT_DIR, submission_filename)

    final_submission_list_s12.sort(key=lambda x: int(x['id']) if x['id'].isdigit() else x['id'])

    with open(final_submission_file_path, 'w', encoding='utf-8') as f:
        json.dump(final_submission_list_s12, f, ensure_ascii=False, indent=2)
    print(f"\nArchivo de submission para Subtask 1.2 ({TARGET_LANG_SUBMISSION}) guardado en: {os.path.abspath(final_submission_file_path)}")
    print(f"  Total de entradas en el archivo de submission: {len(final_submission_list_s12)}")
    print(f"--- Proceso de Predicción para Subtask 1.2 (SOLO {TARGET_LANG_SUBMISSION}) Finalizado ---")

if __name__ == "__main__":
    if not os.path.exists(PATH_SUBTASK1_1_PREDICTIONS):
        print(f"ERROR CRÍTICO: Archivo S1.1 preds NO encontrado: {os.path.abspath(PATH_SUBTASK1_1_PREDICTIONS)}"); exit()
    if not os.path.exists(PATH_ORIGINAL_TWEETS_JSON):
        print(f"ERROR CRÍTICO: Archivo de textos originales NO encontrado: {os.path.abspath(PATH_ORIGINAL_TWEETS_JSON)}"); exit()
    
    # MODEL_TO_USE_FULL_PATH se construye a partir de MODEL_TO_USE_RUN_PATH y MODEL_TO_USE_FILES_SUBDIR
    # Es importante que MODEL_TO_USE_RUN_PATH (el directorio del run) exista,
    # y luego MODEL_TO_USE_FULL_PATH (la subcarpeta con los archivos del modelo) también.
    if not os.path.exists(MODEL_TO_USE_RUN_PATH): # Verificar el directorio del run primero
         print(f"ERROR CRÍTICO: El directorio del run del modelo S1.2 NO encontrado: {os.path.abspath(MODEL_TO_USE_RUN_PATH)}"); exit()
    if not os.path.exists(MODEL_TO_USE_FULL_PATH): 
        print(f"ERROR CRÍTICO: Ruta a los archivos del modelo S1.2 NO encontrada: {os.path.abspath(MODEL_TO_USE_FULL_PATH)}"); exit()
        
    main()