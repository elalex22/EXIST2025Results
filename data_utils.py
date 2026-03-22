# data_utils.py

import re
import emoji # Añadir si decides usarlo

# Expresiones regulares para la limpieza básica
url_re     = re.compile(r'http\S+')
# Modificado para no eliminar el texto de la mención/hashtag completamente, sino reemplazar/modificar
mention_re = re.compile(r'@\w+') # Para reemplazar con un token genérico
hashtag_symbol_re = re.compile(r'#') # Para quitar solo el símbolo

def clean_text_for_cased_models(text: str, demojize_emojis: bool = False) -> str:
    """
    Limpia el texto para modelos cased (como RoBERTa).
    - Elimina URLs.
    - Reemplaza menciones con un token genérico.
    - Opcionalmente, quita el símbolo '#' de los hashtags pero mantiene el texto.
    - Opcionalmente, convierte emojis a su descripción textual.
    - Normaliza espacios.
    - NO convierte a minúsculas.
    """
    text = url_re.sub('', text) # Eliminar URLs primero
    text = mention_re.sub('USERMENTION', text) # Reemplazar menciones
    
    # Opción 1: Eliminar solo el símbolo # de los hashtags
    text = hashtag_symbol_re.sub('', text) 
    # Opción 2: O eliminar el hashtag completo (como antes)
    # hashtag_re = re.compile(r'#\w+')
    # text = hashtag_re.sub('', text)

    if demojize_emojis:
        text = emoji.demojize(text, delimiters=(" EMOJI_", " ")) # e.g., 😂 -> EMOJI_face_with_tears_of_joy 

    text = re.sub(r'\s+', ' ', text) # Normalizar múltiples espacios
    return text.strip()

# La función tokenize y re_all probablemente no la usarás directamente con HF tokenizers.
# Puedes mantenerla si quieres hacer análisis de tokens por tu cuenta, pero no para el input del modelo.
word     = r"(\w+\-?(\w+)?)"
symbols  = r"\.\.\.|[()\.,\'\"\?\¿\!\¡;:%]"
numbers  = r"(?<!\d)(?:\d+(?:\.\d+)?(?:%)?)(?![\d%])"
dates    = r"(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|\d{1,2}:\d{2}(?:\s?(?:a\.?m|p\.?m|am|pm)(?:\.))?)"
url      = r"https?://(?:www\.)?[\w\-.]+(?:\.[a-zA-Z]{2,6})+(?:/[^\s]*)?" # Aunque ya se eliminan
email    = r"\b[\w.-]+@[\w.-]+\.\w{2,}\b"
user     = r"@\w+\b" # Aunque ya se reemplazan
hashtag  = r"#\w+(?:-\w+)*" # Aunque ya se modifica/elimina
acronyms = r"\b(?:[A-Z]{1,2}\.)+[A-Z]?|\b[A-Z]{2,}\b"
emojis_list = sorted(emoji.EMOJI_DATA, key=len, reverse=True)
pattern_emoji = '(' + '|'.join(re.escape(u) for u in emojis_list) + ')'

pattern_all = r"|".join([
    url, email, user, hashtag, dates, acronyms,
    numbers, pattern_emoji, word, symbols
])
re_all = re.compile(pattern_all, re.U)

def tokenize_custom(text: str, reg: re.Pattern = re_all) -> list:
    """
    Tokeniza usando tu expresión regular compuesta.
    """
    return [ text[m.start():m.end()] for m in reg.finditer(text) ]


if __name__ == '__main__':
       # Este bloque solo se ejecuta si corres data_utils.py directamente
    # Es para probar la función clean_text_for_cased_models
    sample_tweet_cased = "Mira @Amiga1 qué #DIVERTIDO 😂, visita https://t.co/fake URL para más info!! TODO BIEN."
    
    print("Original:", sample_tweet_cased)
    
    cleaned_cased_no_demoji = clean_text_for_cased_models(sample_tweet_cased, demojize_emojis=False)
    print("Cleaned (cased, no demoji):", cleaned_cased_no_demoji)

    cleaned_cased_with_demoji = clean_text_for_cased_models(sample_tweet_cased, demojize_emojis=True)
    print("Cleaned (cased, with demoji):", cleaned_cased_with_demoji)