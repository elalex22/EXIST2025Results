import torch
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, texts_or_pre_tokenized_texts, labels, ids, tokenizer_hf, max_len=128,
                 is_pre_tokenized=False,
                 pad_strategy="max_length", truncation_strategy=True, return_tensors_type='pt',
                 problem_type="single_label_classification"):
        """
        Args:
            texts_or_pre_tokenized_texts (list):
                If is_pre_tokenized=False, es una lista de strings (textos limpios).
                Si is_pre_tokenized=True, es una lista de listas de strings (textos pre-tokenizados).
            labels (list, or None):
                For single_label_classification: list of int (label ids).
                For multi_label_classification: list of list of int (binarized labels).
                None si es para test sin etiquetas.
            ids (list, or None): Lista de IDs. None si no se necesitan.
            tokenizer_hf: El tokenizador de Hugging Face (e.g., AutoTokenizer).
            max_len (int): Longitud máxima de la secuencia.
            is_pre_tokenized (bool): Flag para indicar si los textos de entrada ya están pre-tokenizados.
            pad_strategy (str): Estrategia de padding.
            truncation_strategy (bool): Si truncar o no.
            return_tensors_type (str): Tipo de tensores a devolver ('pt' para PyTorch).
            problem_type (str): "single_label_classification" or "multi_label_classification".
        """
        self.texts_or_pre_tokenized_texts = texts_or_pre_tokenized_texts
        self.labels = labels
        self.ids = ids
        self.tokenizer_hf = tokenizer_hf
        self.max_len = max_len
        self.is_pre_tokenized = is_pre_tokenized
        self.pad_strategy = pad_strategy
        self.truncation_strategy = truncation_strategy
        self.return_tensors_type = return_tensors_type
        self.problem_type = problem_type

    def __len__(self):
        return len(self.texts_or_pre_tokenized_texts)

    def __getitem__(self, idx):
        text_input_for_hf = self.texts_or_pre_tokenized_texts[idx]

        inputs = self.tokenizer_hf.encode_plus(
            text_input_for_hf,
            is_split_into_words=self.is_pre_tokenized,
            add_special_tokens=True,
            max_length=self.max_len,
            padding=self.pad_strategy,
            truncation=self.truncation_strategy,
            return_tensors=self.return_tensors_type
        )

        item = {
            'input_ids': inputs['input_ids'].flatten(),
            'attention_mask': inputs['attention_mask'].flatten(),
        }
        
        if self.labels is not None and idx < len(self.labels):
            if self.problem_type == "single_label_classification":
                item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            elif self.problem_type == "multi_label_classification":
                item['labels'] = torch.tensor(self.labels[idx], dtype=torch.float)
            else:
                raise ValueError(f"Unsupported problem_type: {self.problem_type}")
        
        return item

if __name__ == '__main__':
    print("custom_datasets.py cargado. Contiene CustomDataset.")
    print("Para probarla completamente, necesitarías un tokenizador de Hugging Face real y datos.")

    # Mock Tokenizer for testing purposes
    class MockHFTokenizer:
        def __init__(self):
            self.vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "world": 5, ".": 6}
            self.pad_token_id = self.vocab["[PAD]"]
            self.cls_token_id = self.vocab["[CLS]"]
            self.sep_token_id = self.vocab["[SEP]"]

        def encode_plus(self, text, is_split_into_words=False, add_special_tokens=True, 
                        max_length=10, padding="max_length", truncation=True, return_tensors="pt"):
            
            tokens = []
            if add_special_tokens:
                tokens.append(self.cls_token_id)

            if isinstance(text, list) and is_split_into_words: # Pre-tokenized
                for token_str in text:
                    tokens.append(self.vocab.get(token_str.lower(), self.vocab["[UNK]"]))
            elif isinstance(text, str): # String input
                for token_str in text.split(): # Simple split for mock
                    tokens.append(self.vocab.get(token_str.lower(), self.vocab["[UNK]"]))
            
            if add_special_tokens:
                tokens.append(self.sep_token_id)

            # Truncation
            if truncation and len(tokens) > max_length:
                tokens = tokens[:max_length-1] + [self.sep_token_id] if add_special_tokens else tokens[:max_length]


            # Padding
            attention_mask = [1] * len(tokens)
            if padding == "max_length":
                pad_len = max_length - len(tokens)
                tokens.extend([self.pad_token_id] * pad_len)
                attention_mask.extend([0] * pad_len)

            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor([tokens]),
                    "attention_mask": torch.tensor([attention_mask])
                }
            return {"input_ids": tokens, "attention_mask": attention_mask}

        def __call__(self, *args, **kwargs): # Make it callable like AutoTokenizer
            return self.encode_plus(*args, **kwargs)

    mock_tokenizer = MockHFTokenizer()
    
    # Caso 1: Single-label
    sample_texts_single = ["Hello world.", "Another text to test."]
    sample_labels_single_ids = [0, 1] 
    sample_ids_generic = ["id_s1", "id_s2"]
    dataset_single = CustomDataset(sample_texts_single, sample_labels_single_ids, sample_ids_generic, 
                                   mock_tokenizer, problem_type="single_label_classification", max_len=8)
    print("\nDataset single-label (strings):")
    if len(dataset_single) > 0: print(dataset_single[0])

    # Caso 2: Multi-label
    sample_texts_multi = ["This is multi label text.", "And this is another multi label example."]
    sample_labels_multi_bin = [[1,0,1,0,0], [0,1,0,0,1]]
    dataset_multi = CustomDataset(sample_texts_multi, sample_labels_multi_bin, sample_ids_generic, 
                                  mock_tokenizer, problem_type="multi_label_classification", max_len=10)
    print("\nDataset multi-label (strings):")
    if len(dataset_multi) > 0: print(dataset_multi[0])

    # Caso 3: Multi-label con pre-tokens
    sample_texts_multi_pre_tokens = [
       ["This", "is", "pretokenized", "multi", "label", "."],
       ["Another", "example", "of", "tokens", "multi", "label", "."]
    ]
    dataset_multi_pretok = CustomDataset(sample_texts_multi_pre_tokens, sample_labels_multi_bin, sample_ids_generic,
                                        mock_tokenizer, is_pre_tokenized=True, problem_type="multi_label_classification", max_len=10)
    print("\nDataset multi-label (pre-tokens):")
    if len(dataset_multi_pretok) > 0: print(dataset_multi_pretok[0])

