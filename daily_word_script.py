from fastapi import FastAPI
import uvicorn
import requests
import xml.etree.ElementTree as ET
import re
import nltk
from nltk.corpus import stopwords
import os

# Setup
app = FastAPI()

# We need to tell NLTK to download data if it's not there
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('tokenizers/punkt_tab')
        nltk.data.find('corpora/stopwords')
        nltk.data.find('taggers/averaged_perceptron_tagger_eng')
    except LookupError:
        nltk.download('punkt')
        nltk.download('punkt_tab')
        nltk.download('stopwords')
        nltk.download('averaged_perceptron_tagger_eng')

download_nltk_data()

# Helper functions

def get_rare_word(text):
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    
    candidates = []
    for word in tokens:
        word = word.lower()
        if word not in stop_words and word.isalpha() and len(word) > 6:
            candidates.append(word)
            
    if candidates:
        return max(candidates, key=len)
    else:
        return None

def get_context_sentence(full_text, target_word):
    sentences = nltk.sent_tokenize(full_text)
    for sent in sentences:
        if target_word.lower() in sent.lower():
            return sent
    return sentences[0] if sentences else full_text

def get_pos_tag(sentence, target_word):
    tokens = nltk.word_tokenize(sentence)
    tagged = nltk.pos_tag(tokens)
    for word, tag in tagged:
        if word.lower() == target_word.lower():
            return tag
    return None

def map_nltk_to_api(nltk_tag):
    if not nltk_tag: return None
    if nltk_tag.startswith('N'): return 'noun'
    if nltk_tag.startswith('V'): return 'verb'
    if nltk_tag.startswith('J'): return 'adjective'
    if nltk_tag.startswith('R'): return 'adverb'
    return None

def get_definition_wiki(word, preferred_pos=None):
    try:
        user_email = os.getenv("CONTACT_EMAIL", "anonymous@example.com")

        url = f"https://en.wiktionary.org/api/rest_v1/page/definition/{word}"
        headers = {"User-Agent": f"DailyVocabWidget/1.0 ({user_email})"}
        response = requests.get(url, headers=headers)
        
        if response.status_code != 200:
            return None
            
        data = response.json()
        if "en" not in data:
            return None
            
        meanings = data["en"]
        selected_def = None
        
        if preferred_pos:
            target_pos = preferred_pos.capitalize()
            for m in meanings:
                if m['partOfSpeech'] == target_pos:
                    selected_def = m['definitions'][0]['definition']
                    break
        
        if not selected_def:
            selected_def = meanings[0]['definitions'][0]['definition']
        
        clean_def = re.sub('<[^<]+?>', '', selected_def)
        return clean_def

    except Exception as e:
        print(f"Wiktionary Error: {e}")
        return None

#  Main endpooint
@app.get("/daily-word")
def get_daily_word():
    # Step 1: ArXiv
    try:
        r = requests.get("http://export.arxiv.org/api/query?search_query=cat:cs.LG&start=0&max_results=1")
        root = ET.fromstring(r.text)
        atom_ns = "{http://www.w3.org/2005/Atom}" 
        entry = root.find(f'{atom_ns}entry')
        
        if entry is None:
            return {"error": "No ArXiv entry found"}
            
        title = entry.find(f'{atom_ns}title').text.replace('\n', ' ')
        summary = entry.find(f'{atom_ns}summary').text.replace('\n', ' ')
    except Exception as e:
        return {"error": f"ArXiv fetch failed: {str(e)}"}

    # Step 2: Processing
    target_word = get_rare_word(summary)
    if not target_word:
        return {"error": "No rare word found"}

    sentence = get_context_sentence(summary, target_word)
    tag = get_pos_tag(sentence, target_word)
    api_tag = map_nltk_to_api(tag)
    
    # Step 3: Definition
    definition = get_definition_wiki(target_word, api_tag)
    
    if not definition:
        return {"error": f"Could not find definition for {target_word}"}

    # Return a Dictionary (JSON)
    return {
        "word": target_word,
        "definition": definition,
        "context": sentence,
        "source": title
    }

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=7999)