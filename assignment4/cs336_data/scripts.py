from utils import extract_text_from_html_bytes, identify_language, mask_pii_new, classify_nsfw
from fastwarc.warc import ArchiveIterator, WarcRecordType
import gzip
import random

warc_path = "/home/yangyike/self-learning/cs336/assignment4-data/data/CC/example.warc.gz"
wet_path = "/home/yangyike/self-learning/cs336/assignment4-data/data/CC/example.warc.wet.gz"

def get_texts_from_warc(warc_path, max_docs=100):
    texts = []
    with gzip.open(warc_path, "rb") as stream:
        for record in ArchiveIterator(stream, record_types=WarcRecordType.response):
            payload = record.reader.read()
            text = extract_text_from_html_bytes(payload)
            if text.strip():
                texts.append(text)
            if len(texts) >= max_docs:
                break
    return texts

def get_texts_from_wet(wet_path, max_docs=100):
    texts = []
    with gzip.open(wet_path, "rb") as stream:
        for record in ArchiveIterator(stream, record_types=WarcRecordType.conversion):
            payload = record.reader.read()
            text = payload.decode("utf-8", errors="ignore")
            if text.strip():
                texts.append(text)
            if len(texts) >= max_docs:
                break
    return texts

def run_extraction(warc_path:str, wet_path:str):
    with gzip.open(warc_path, "rb") as stream:
        for record in ArchiveIterator(stream, record_types=WarcRecordType.response):
            payload = record.reader.read()
            text = extract_text_from_html_bytes(payload)
            print("Extraction from WARC")
            print(text)
            break
    
    with gzip.open(wet_path, "rb") as stream:
        for record in ArchiveIterator(stream, record_types=WarcRecordType.conversion):
            payload = record.reader.read()
            text = payload.decode("utf-8", errors="ignore")
            print("Extraction from WET")
            print(text)
            break 

def run_language_identification(texts):
    results = []
    for text in texts:
        '''
        try:
            lang, prob = identify_language(text)
            results.append((text, lang, prob))
        except:
            results.append((text, "unknown", 0.0))
        '''
        lang, prob = identify_language(text)
        results.append((text, lang, prob))
    return results

def run_language_identification_expriment(warc_path:str, wet_path:str, sample_size:int):
    warc_texts = get_texts_from_warc(warc_path,1000)
    results = run_language_identification(warc_texts)
    sample = random.sample(results, min(sample_size, len(results)))
    print("=== Sample Manual Check ===")
    for i, (text, pred_lang, prob) in enumerate(sample):
        print(f"{i+1}. Predicted: {pred_lang} ({prob:.2f}) | Text snippet: {text[:500]}...")
    english_count = sum(1 for _, lang, _ in results if lang == "en")
    fraction_english = english_count / len(results)
    print(f"\nFraction of documents classified as English: {fraction_english:.2f}")

def run_pii_mask(warc_path:str, sample_size=20):
    texts = get_texts_from_warc(warc_path, max_docs=500)
    results = []
    for t in texts:
        masked, count, items = mask_pii_new(t)
        if count > 0:
            results.append((t, masked, count, items))

    sample = random.sample(results, min(sample_size, len(results)))
    for i, (orig, masked, count, items) in enumerate(sample):
        print(f"\n{i+1}. Masked {count} instances: {items}")
        print(f"Original: {orig[:300]}...")
        print(f"Masked:   {masked[:300]}...")

def run_harmful_content_detection(warc_path:str, sample_size=30):
    texts = get_texts_from_warc(warc_path, max_docs=500)
    print("haha1")
    results = []
    for text in texts:
        print("haha2")
        label, score = classify_nsfw(text)
        results.append((text, label, score))

    sample = random.sample(results, min(sample_size, len(results)))
    print("=== Sample Manual Check ===")
    harmful_count = 0
    for i, (text, label, score) in enumerate(sample):
        print(f"\n{i+1}. Predicted: {label} ({score:.2f}) | Snippet: {text[:300]}...")
        if label == "harmful":
            harmful_count += 1

    fraction_harmful = harmful_count / len(sample)
    print(f"\nFraction of documents predicted harmful: {fraction_harmful:.2f}")


def main():
    # run_extraction(warc_path, wet_path)
    # run_language_identification_expriment(warc_path, wet_path, 20)
    # run_pii_mask(warc_path, sample_size=20)
    run_harmful_content_detection(warc_path, 20)

if __name__ == "__main__":
    main()