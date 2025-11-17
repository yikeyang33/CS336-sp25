from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding
from typing import Any
import fasttext
import regex as re
import nltk
from nltk.tokenize import word_tokenize
from sympy import false

def extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    enc = detect_encoding(html_bytes)
    html_string = html_bytes.decode(enc, errors="ignore")
    return extract_plain_text(html_string)

def identify_language(text: str) -> tuple[Any, float]:
    model_path = "/home/yangyike/self-learning/cs336/assignment4-data/data/classifier/lid.176.bin"

    model = fasttext.load_model(model_path)

    # merge the text in a single line
    text = ' '.join(text.split())

    label, probability = model.predict(text)

    label = label[0].replace("__label__", "")

    probability = probability[0]

    return label, probability

def mask_emails(text: str) -> tuple[str, int]:
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'

    matches = re.findall(email_pattern, text)
    count = len(matches)

    masked_text = re.sub(email_pattern, "|||EMAIL_ADDRESS|||", text)

    return masked_text, count

def mask_phone_numbers(text: str) -> tuple[str, int]:
    phone_pattern = r'''
        (?:\+1[\s\-\.]?)?              # 可选国家码 +1
        (?:\(?\d{3}\)?[\s\-\.]?)       # 区号，可以是 (123) 或 123
        \d{3}[\s\-\.]?\d{4}            # 剩下的7位数字
    '''
    
    matches = re.findall(phone_pattern, text, re.VERBOSE | re.IGNORECASE)
    count = len(matches)
    
    masked_text = re.sub(phone_pattern, "|||PHONE_NUMBER|||", text, flags=re.VERBOSE | re.IGNORECASE)

    return masked_text, count

def mask_ips(text: str) -> tuple[str, int]:
    ip_pattern = r'\b(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)){3}\b'
    
    matches = re.findall(ip_pattern, text)
    count = len(matches)
    
    masked_text = re.sub(ip_pattern, "|||IP_ADDRESS|||", text)
    
    return masked_text, count

def mask_ppi(text: str) -> tuple[str, int]:
    total_count = 0

    text, c1 = mask_emails(text)
    total_count += c1
    text, c2 = mask_phone_numbers(text)
    total_count += c2
    text, c3 = mask_ips(text)
    total_count += c3

    return text, total_count

def mask_pii_new(text: str) -> tuple[str, int, list[str]]:
    total_count = 0
    masked_items = []

    # Emails
    email_pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    emails = re.findall(email_pattern, text)
    masked_items.extend(emails)
    total_count += len(emails)
    text = re.sub(email_pattern, "|||EMAIL_ADDRESS|||", text)

    # Phone numbers
    phone_pattern = r"""
        (?:\+1[\s\-\.]?)?              
        (?:\(?\d{3}\)?[\s\-\.]?)       
        \d{3}[\s\-\.]?\d{4}            
    """
    phones = re.findall(phone_pattern, text, re.VERBOSE | re.IGNORECASE)
    masked_items.extend(phones)
    total_count += len(phones)
    text = re.sub(phone_pattern, "|||PHONE_NUMBER|||", text, flags=re.VERBOSE | re.IGNORECASE)

    # IP addresses
    ip_pattern = r"\b(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)){3}\b"
    ips = re.findall(ip_pattern, text)
    masked_items.extend(ips)
    total_count += len(ips)
    text = re.sub(ip_pattern, "|||IP_ADDRESS|||", text)

    return text, total_count, masked_items

def classify_nsfw(text: str) -> tuple[Any, float]:
    model_path = "/home/yangyike/self-learning/cs336/assignment4-data/data/classifier/dolma_fasttext_nsfw_jigsaw_model.bin"
    
    model = fasttext.load_model(model_path)

    text = ' '.join(text.split())

    label, prob = model.predict(text)

    label = label[0].replace("__label__", "") #type:ignore

    return label, prob[0]

def classify_toxic_speech(text: str) -> tuple[Any, float]:
    model_path = "/home/yangyike/self-learning/cs336/assignment4-data/data/classifier/dolma_fasttext_hatespeech_jigsaw_model.bin"
    
    model = fasttext.load_model(model_path)

    text = ' '.join(text.split())

    label, prob = model.predict(text)

    label = label[0].replace("__label__", "") #type:ignore

    return label, prob[0]

def gopher_quality_filter(text: str) -> bool:
    words = word_tokenize(text)
    if not words: 
        return False

    if len(words) < 50 or len(words) > 100000:
        return false
    
    alphabetic_word = 0
    word_total_length = 0

    for word in words:
        if any(c.isalpha() for c in word):
            alphabetic_word += 1
        word_total_length += len(word)
        
    mean_word_length = word_total_length / len(words)
    alphabetic_ratio = alphabetic_word / len(words)

    if mean_word_length < 3 or mean_word_length > 10: 
        return false

    if alphabetic_ratio < 0.8:
        return false
    
    lines = text.splitlines()
    ellipsis_lines = [line for line in lines if line.strip().endswith("...")]
    ellipsis_ratio = len(ellipsis_lines) / len(lines)
    if ellipsis_ratio > 0.3:
        return False
    

    return True