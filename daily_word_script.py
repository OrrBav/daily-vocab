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

# Words that are long but "boring" in a research context
ACADEMIC_STOPWORDS = {
    "proposed", "approach", "method", "results", "performance", "algorithm", 
    "architecture", "network", "learning", "training", "using", "based", 
    "paper", "model", "data", "problem", "tasks", "state-of-the-art", 
    "experiments", "demonstrate", "specifically", "general", "however"
}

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
        clean_word = word.lower()
        if (clean_word not in stop_words and 
                    clean_word not in ACADEMIC_STOPWORDS and 
                    clean_word.isalpha() and 
                    len(clean_word) > 6):
                    candidates.append(clean_word)
            
    # Return unique candidates sorted by length (longest first)
    # We return a list now, so the main loop can try multiple words
    unique_candidates = list(set(candidates))
    return sorted(unique_candidates, key=len, reverse=True)[:5]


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

def fetch_wiktionary_def(word, preferred_pos=None):
    """Base function to hit the API"""
    try:
        url = f"https://en.wiktionary.org/api/rest_v1/page/definition/{word}"
        # Use an env var for email in production, or a placeholder for now
        headers = {"User-Agent": "DailyVocabWidget/1.0 (contact@example.com)"}
        response = requests.get(url, headers=headers)
        
        if response.status_code != 200:
            return None
        
        data = response.json()
        if "en" not in data: return None
        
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
            
        # Clean HTML
        clean_def = re.sub('<[^<]+?>', '', selected_def)
        return clean_def
    except:
        return None

def get_smart_definition(word, pos_tag):
    """
    Wrapper that handles the 'Root Word' logic.
    If def is 'Pertaining to X', fetch X.
    """
    # 1. Get initial definition
    definition = fetch_wiktionary_def(word, pos_tag)
    if not definition:
        return None

    # 2. Check for "Pertaining to X" or "relating to X"
    # Regex looks for patterns like: "Of or pertaining to convolution"
    match = re.search(r"(?:pertaining to|relating to|form of|plural of) ([a-zA-Z]+)", definition, re.IGNORECASE)
    
    if match:
        root_word = match.group(1)
        print(f"Detected root word: {root_word}") # Debug log
        
        # 3. Fetch root definition
        root_def = fetch_wiktionary_def(root_word)
        
        if root_def:
            # Combine them: "Of convolution (A mathematical operation...)"
            return f"{definition} → {root_word.capitalize()}: {root_def}"
            
    return definition


#  Main endpooint
@app.get("/daily-word")
def get_daily_word():
    try:
        # Sort by Date to get FRESH papers
        url = "http://export.arxiv.org/api/query?search_query=cat:cs.LG&sortBy=submittedDate&sortOrder=descending&start=0&max_results=1"
        r = requests.get(url)
        root = ET.fromstring(r.text)
        atom_ns = "{http://www.w3.org/2005/Atom}" 
        entry = root.find(f'{atom_ns}entry')
        
        if entry is None:
            return {"error": "No ArXiv entry found"}
            
        title = entry.find(f'{atom_ns}title').text.replace('\n', ' ')
        summary = entry.find(f'{atom_ns}summary').text.replace('\n', ' ')
        
    except Exception as e:
        return {"error": f"ArXiv fetch failed: {str(e)}"}

    #  Get list of candidates (filtered by academic stoplist)
    candidate_words = get_rare_word(summary)
    
    if not candidate_words:
        return {"error": "No interesting words found."}

    # Loop through candidates until we find one with a definition
    for target_word in candidate_words:
        sentence = get_context_sentence(summary, target_word)
        tag = get_pos_tag(sentence, target_word)
        api_tag = map_nltk_to_api(tag)
        
        # Smart Recursive Definition
        definition = get_smart_definition(target_word, api_tag)
        
        if definition:
            return {
                "word": target_word,
                "definition": definition,
                "context": sentence,
                "source": title
            }

    return {"error": "Could not find definitions for any candidates."}


if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=10000)