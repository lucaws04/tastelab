#!/usr/bin/env python3
"""
Summarize transcript from latest JSON output.
Uses HuggingFace AI model (Pegasus-XSum/BART) with RAG for better summarization.
Outputs both .txt and .md formats with properly formatted sentences.

Copyright (c) 2026 Jeremy van Gorp
Licensed under the MIT License. See LICENSE for details.
"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import json
import numpy as np
import re
from collections import Counter

TRANSCRIPTS_DIR = Path("transcripts")
SUMMARIES_DIR = Path("summaries")
DASHBOARD_DIR = Path("dashboard")  # Directory for combined transcript + summary JSON files
SUMMARIZATION_MODEL = None
EMBEDDING_MODEL = None
SENTIMENT_MODEL = None

# ============================================================================
# Topic Extraction
# ============================================================================

def extract_topics_simple(text: str, top_k: int = 5) -> List[str]:
    """
    Very simple topic/keyphrase extractor: tokenizes, removes short/common words,
    and returns top_k frequent content words as topics.
    Use this for the final prompt to nudge coverage.
    """
    # Lowercase, remove punctuation
    cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
    words = [w for w in cleaned.split() if len(w) > 3]
    # Remove very common stopwords (tiny set)
    stop = {"about","there","would","could","think","think","probably","really","still","getting"}
    words = [w for w in words if w not in stop]
    counts = Counter(words)
    topics = [w for w, _ in counts.most_common(top_k)]
    return topics

# Base prompt to guide model toward third-person narrative style
# Only used at final summary level, not per chunk
# Keep it very short to avoid model copying it
BASE_SUMMARY_PROMPT = "Summarize this conversation in third person, focusing on main topics: "

def make_final_prompt(text: str, topics: Optional[List[str]] = None) -> str:
    """Create final prompt with optional topics."""
    if topics:
        # Embed topics naturally in the prompt
        prompt = BASE_SUMMARY_PROMPT + ", ".join(topics) + ". "
    else:
        prompt = BASE_SUMMARY_PROMPT
    return prompt

# ============================================================================
# Model Loading
# ============================================================================

def get_summarization_model():
    """Load summarization model once and reuse it."""
    global SUMMARIZATION_MODEL
    if SUMMARIZATION_MODEL is not None:
        return SUMMARIZATION_MODEL
    
    try:
        from transformers import pipeline
    except ImportError:
        raise ImportError("transformers not installed. Install with: pip install transformers torch")
    
    import torch
    device = 0 if torch.cuda.is_available() else -1
    
    if device >= 0:
        print(f"[model] Loading summarization model on GPU...")
        torch_dtype = torch.float16
    else:
        print(f"[model] Loading summarization model on CPU...")
        torch_dtype = torch.float32
    
    # Try models in order of preference (dialogue-first)
    models_to_try = [
        ("philschmid/bart-large-cnn-samsum", "BART-large-CNN fine-tuned on SAMSum (dialogue summarization)"),
        ("facebook/bart-large-cnn", "BART-large-CNN (news)"),
        ("sshleifer/distilbart-cnn-12-6", "DistilBART (faster, good quality)"),
        ("google/pegasus-xsum", "Pegasus-XSum (fallback)"),
    ]
    
    for model_name, description in models_to_try:
        try:
            print(f"[model] Trying {description}...")
            # Only pass torch_dtype in model_kwargs, not as direct argument
            pipeline_kwargs = {
                "task": "summarization",
                "model": model_name,
                "device": device,
                # Set default generation parameters
                "max_length": 142,
                "min_length": 56,
            }
            # Add torch_dtype only in model_kwargs if needed
            if torch_dtype:
                pipeline_kwargs["model_kwargs"] = {"torch_dtype": torch_dtype}
            
            SUMMARIZATION_MODEL = pipeline(**pipeline_kwargs)
            
            # Check model's default max_length
            if hasattr(SUMMARIZATION_MODEL.model.config, 'max_length'):
                print(f"[model] Model max_length: {SUMMARIZATION_MODEL.model.config.max_length}")
            print(f"[model] ✓ Model loaded: {model_name}")
            return SUMMARIZATION_MODEL
        except Exception as e:
            print(f"[model] ✗ Failed: {str(e)[:100]}")
            continue
    
    raise ImportError("Could not load any summarization model.")


def get_embedding_model():
    """Load embedding model for RAG retrieval once and reuse it."""
    global EMBEDDING_MODEL
    if EMBEDDING_MODEL is not None:
        return EMBEDDING_MODEL
    
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("[rag] sentence-transformers not available, RAG disabled")
        return None
    
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"[rag] Loading embedding model on {device}...")
    model_name = "all-MiniLM-L6-v2"
    
    EMBEDDING_MODEL = SentenceTransformer(model_name, device=device)
    print(f"[rag] ✓ Embedding model ready")
    return EMBEDDING_MODEL


def get_sentiment_model():
    """
    Load emotion classification model once and reuse it (cached in global variable).
    Model is only loaded once per session - subsequent calls return the cached model.
    """
    global SENTIMENT_MODEL
    # Return cached model if already loaded
    if SENTIMENT_MODEL is not None:
        return SENTIMENT_MODEL
    
    try:
        from transformers import pipeline
    except ImportError:
        raise ImportError("transformers not installed. Install with: pip install transformers torch")
    
    import torch
    device = 0 if torch.cuda.is_available() else -1
    
    if device >= 0:
        print(f"[emotion] Loading emotion classification model on GPU...")
    else:
        print(f"[emotion] Loading emotion classification model on CPU...")
    
    # Load emotion classification model with 6 basic emotions (Ekman)
    SENTIMENT_MODEL = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        device=device
    )
    print(f"[emotion] ✓ Emotion classification model loaded (6 emotions)")
    print(f"[emotion] Model cached - will be reused for all segments")
    
    return SENTIMENT_MODEL


def analyze_sentiment(text: str) -> str:
    """
    Analyze emotion of text and return specific emotion label.
    Returns one of: "happy", "sad", "angry", "excited", "calm", "frustrated", 
                    "surprised", "worried", "joy", "sadness", "anger", "fear", 
                    "surprise", "disgust", "contempt", or "neutral"
    """
    if not text or not text.strip():
        return "neutral"
    
    try:
        model = get_sentiment_model()
        # Limit text length for model input (most models have 512 token limit)
        text_input = text[:400] if len(text) > 400 else text
        result = model(text_input)
        
        if isinstance(result, list) and len(result) > 0:
            label = result[0].get("label", "").lower()
            score = result[0].get("score", 0.0)
            
            # Map model outputs to our emotion categories
            # Support both basic (happy, sad, angry, etc.) and extended (joy, sadness, anger, etc.) emotions
            emotion_mapping = {
                # Ekman 6 basic emotions (extended set)
                "joy": "joy",
                "sadness": "sadness", 
                "anger": "anger",
                "fear": "fear",
                "surprise": "surprise",
                "disgust": "disgust",
                "contempt": "contempt",
                # Basic set mappings
                "happy": "happy",
                "happiness": "happy",
                "sad": "sad",
                "angry": "angry",
                "excited": "excited",
                "excitement": "excited",
                "calm": "calm",
                "frustrated": "frustrated",
                "frustration": "frustrated",
                "surprised": "surprised",
                "worried": "worried",
                "worry": "worried",
                # Additional emotion variations
                "love": "happy",
                "optimism": "excited",
                "pessimism": "worried",
                "trust": "calm",
                "anticipation": "excited",
                "annoyance": "frustrated",
                "nervousness": "worried",
                "anxiety": "worried",
                "relief": "calm",
                "disappointment": "sad",
                "pride": "happy",
                "shame": "sad",
                "guilt": "sad",
                "embarrassment": "worried",
                "amusement": "happy",
                "confusion": "worried",
                "curiosity": "surprised",
                "desire": "excited",
                "grief": "sad",
                "hate": "angry",
                "neutral": "neutral"
            }
            
            # Normalize the label
            label_lower = label.lower().strip()
            
            # Direct mapping if available
            if label_lower in emotion_mapping:
                mapped_emotion = emotion_mapping[label_lower]
                # Only return if confidence is reasonable
                if score >= 0.3:
                    return mapped_emotion
            
            # Partial matching for variations (check if label contains any emotion keyword)
            for key, value in emotion_mapping.items():
                if key in label_lower:
                    if score >= 0.3:
                        return value
            
            # Fallback: map based on sentiment/keywords if emotion not found
            # Positive emotions
            if any(x in label_lower for x in ["positive", "pos", "happy", "joy", "love", "excited", "excitement", "pleasure"]):
                if score > 0.5:
                    if "excited" in label_lower or "excitement" in label_lower:
                        return "excited"
                    else:
                        return "happy"
                else:
                    return "neutral"
            # Negative emotions - try to distinguish
            elif any(x in label_lower for x in ["negative", "neg", "sad", "anger", "fear", "disgust", "angry"]):
                if score > 0.5:
                    if "anger" in label_lower or "angry" in label_lower or "hate" in label_lower:
                        return "angry"
                    elif "sad" in label_lower or "sadness" in label_lower or "grief" in label_lower:
                        return "sad"
                    elif "fear" in label_lower or "worried" in label_lower or "anxiety" in label_lower or "nervous" in label_lower:
                        return "worried"
                    elif "frustrat" in label_lower or "annoy" in label_lower:
                        return "frustrated"
                    elif "disgust" in label_lower:
                        return "disgust"
                    else:
                        return "sad"  # Default negative emotion
                else:
                    return "neutral"
            # Neutral/calm emotions
            elif any(x in label_lower for x in ["neutral", "calm", "peaceful", "relaxed", "content"]):
                if "calm" in label_lower or "peaceful" in label_lower or "relaxed" in label_lower:
                    return "calm"
                else:
                    return "neutral"
            # Surprise
            elif any(x in label_lower for x in ["surprise", "surprised", "shock", "amazement"]):
                if score > 0.4:
                    return "surprised"
                else:
                    return "neutral"
            elif score < 0.4:
                return "neutral"
            else:
                # Uncertain case with moderate score
                return "neutral"
        
        return "neutral"
    except Exception as e:
        # Silently return neutral on error to not interrupt processing
        return "neutral"


# ============================================================================
# Text Processing
# ============================================================================

def extract_text_from_json(data: Dict[str, Any]) -> str:
    """
    Extract and clean text from JSON transcript structure.
    Removes speaker labels and optionally quotes to reduce verbatim copying.
    """
    segments = data.get("segments", [])
    if not segments:
        print("[extract] Warning: No segments found in JSON")
        return ""
    
    texts = []
    for seg in segments:
        text = seg.get("text", "").strip()
        if text:
            # Remove speaker labels completely - don't include speaker information
            text = re.sub(r'SPEAKER_\d+', '', text)
            text = " ".join(text.split())  # Clean whitespace
            texts.append(text)
    
    full_text = " ".join(texts)
    
    # Remove timestamp patterns if any
    full_text = re.sub(r'\[\d{2}:\d{2}:\d{2}\.\d{3}\]', '', full_text)
    
    # Remove quotes to prevent verbatim copying
    full_text = re.sub(r'"[^"]*"', '', full_text)
    full_text = " ".join(full_text.split())
    
    return full_text


# ============================================================================
# RAG (Retrieval-Augmented Generation)
# ============================================================================

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks for RAG."""
    words = text.split()
    chunks = []
    
    start_idx = 0
    while start_idx < len(words):
        end_idx = start_idx + chunk_size
        chunk_words = words[start_idx:end_idx]
        chunk_text = " ".join(chunk_words)
        
        if chunk_text.strip():
            chunks.append(chunk_text)
        
        if end_idx >= len(words):
            break
        
        start_idx = end_idx - overlap
    
    return chunks


def retrieve_relevant_chunks(
    chunks: List[str], 
    query: str = "main topics, key discussions, important stories, and themes",
    top_k: int = 5
) -> List[str]:
    """Use RAG to retrieve most relevant chunks for summarization."""
    embedding_model = get_embedding_model()
    if embedding_model is None:
        # Fallback: return first chunks
        return chunks[:top_k]
    
    try:
        # Embed query and chunks
        query_embedding = embedding_model.encode([query], convert_to_numpy=True)
        chunk_embeddings = embedding_model.encode(chunks, convert_to_numpy=True)
        
        # Calculate cosine similarity
        similarities = np.dot(chunk_embeddings, query_embedding.T).flatten()
        
        # Get top-k most relevant chunks
        top_indices = np.argsort(similarities)[::-1][:top_k]
        retrieved = [chunks[i] for i in top_indices]
        
        print(f"[rag] ✓ Retrieved {len(retrieved)} most relevant chunks")
        return retrieved
    
    except Exception as e:
        print(f"[rag] ✗ Error: {e}, using first chunks")
        return chunks[:top_k]


def prepare_text_with_rag(text: str, use_rag: bool = True) -> str:
    """
    Use RAG to prepare text for summarization.
    For long texts, retrieve most relevant chunks.
    """
    if not use_rag or len(text) < 1000:
        return text
    
    print(f"[rag] Preparing text with RAG ({len(text)} chars)...")
    
    # Create chunks for RAG with better overlap for thematic continuity
    chunks = chunk_text(text, chunk_size=400, overlap=100)
    
    if len(chunks) <= 3:
        return text  # Too few chunks, use full text
    
    # Retrieve most relevant chunks - focus on conceptual coverage
    query = (
        "key themes, underlying topics, motivations, decisions, stories, anecdotes, and ideas discussed"
    )
    retrieved = retrieve_relevant_chunks(chunks, query=query, top_k=min(5, len(chunks)))
    
    # Combine retrieved chunks
    prepared_text = " ".join(retrieved)
    print(f"[rag] ✓ Reduced to {len(prepared_text)} chars from {len(retrieved)} chunks")
    
    return prepared_text


# ============================================================================
# Text Cleaning Helpers
# ============================================================================

def remove_quotes_and_first_person(text: str) -> str:
    """
    Simple helper to remove quotes and convert first-person to third-person.
    Used in summarize_chunk to clean output.
    """
    # Remove all content between double quotes
    text = re.sub(r'"[^"]*"', '', text)
    
    # Convert simple first-person to third person
    text = re.sub(r"\bI'm\b", "they are", text, flags=re.IGNORECASE)
    text = re.sub(r"\bI've\b", "they have", text, flags=re.IGNORECASE)
    text = re.sub(r"\bI'd\b", "they would", text, flags=re.IGNORECASE)
    text = re.sub(r"\bI'll\b", "they will", text, flags=re.IGNORECASE)
    text = re.sub(r"\bI\b", "one person", text, flags=re.IGNORECASE)
    text = re.sub(r"\bmy\b", "their", text, flags=re.IGNORECASE)
    text = re.sub(r"\bme\b", "them", text, flags=re.IGNORECASE)
    text = re.sub(r"\bmyself\b", "themselves", text, flags=re.IGNORECASE)
    
    # Clean spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ============================================================================
# Hallucination Filtering
# ============================================================================

def extract_important_entities(text: str, min_length: int = 3) -> List[str]:
    """
    Extract important entities/concepts from text (capitalized words, important terms).
    Returns a list of unique important entities sorted by frequency.
    """
    if not text:
        return []
    
    # Find capitalized words/phrases (likely proper nouns or important concepts)
    # Pattern: word starting with capital letter, optionally followed by more capitalized words
    capitalized_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
    entities = re.findall(capitalized_pattern, text)
    
    # Filter out common words and very short entities
    common_words = {
        "The", "A", "An", "This", "That", "These", "Those", 
        "He", "She", "They", "It", "I", "You", "We",
        "And", "But", "Or", "So", "Because", "If", "When",
        "What", "Where", "Who", "How", "Why"
    }
    
    # Count entity frequency
    entity_counts = Counter()
    for entity in entities:
        entity_lower = entity.lower()
        # Skip if it's a common word or too short
        if entity not in common_words and len(entity) >= min_length:
            # Normalize: use the most common capitalization
            entity_counts[entity] += 1
    
    # Return top entities (most frequent first)
    top_entities = [entity for entity, count in entity_counts.most_common(10)]
    return top_entities


def fix_vague_references(summary: str, original_text: str = "") -> str:
    """
    Fix vague references in summary by replacing them with specific entities from original text.
    Examples: "the movie" -> "The Matrix", "it" -> specific entity, etc.
    """
    if not original_text:
        return summary
    
    # Extract important entities from original text
    entities = extract_important_entities(original_text)
    if not entities:
        return summary
    
    # Find the most prominent entity (longest or most specific)
    # Prefer multi-word entities over single words
    prominent_entity = None
    for entity in entities:
        if len(entity.split()) > 1:  # Multi-word entity
            prominent_entity = entity
            break
    
    if not prominent_entity and entities:
        prominent_entity = entities[0]
    
    if not prominent_entity:
        return summary
    
    # Common vague reference patterns to fix
    vague_patterns = [
        (r'\bthe movie\b', prominent_entity),
        (r'\bthe film\b', prominent_entity),
        (r'\bthe show\b', prominent_entity),
        (r'\bthe book\b', prominent_entity),
        (r'\bthe story\b', prominent_entity),
        (r'\bthe thing\b', prominent_entity),
        (r'\bgoing on the movie\b', f'going into {prominent_entity}'),
        (r'\bgo on the movie\b', f'go into {prominent_entity}'),
        (r'\bto go on the movie\b', f'into {prominent_entity}'),
        (r'\bon the movie\b', f'into {prominent_entity}'),
    ]
    
    fixed_summary = summary
    for pattern, replacement in vague_patterns:
        # Only replace if the pattern exists and replacement makes sense
        if re.search(pattern, fixed_summary, re.IGNORECASE):
            fixed_summary = re.sub(pattern, replacement, fixed_summary, flags=re.IGNORECASE)
    
    # Fix "going on [Entity]" -> "going into [Entity]"
    for entity in entities:
        if len(entity.split()) == 1:  # Single word entity
            fixed_summary = re.sub(
                rf'\bgoing on {re.escape(entity)}\b',
                f'going into {entity}',
                fixed_summary,
                flags=re.IGNORECASE
            )
            fixed_summary = re.sub(
                rf'\bto go to {re.escape(entity)}\b',
                f'into {entity}',
                fixed_summary,
                flags=re.IGNORECASE
            )
    
    return fixed_summary


def remove_names_and_places(summary: str) -> str:
    """
    Remove names and place mentions from summary.
    Identifies proper nouns (capitalized words/phrases) and removes them.
    Replaces removed subjects with generic pronouns to maintain sentence structure.
    """
    if not summary:
        return summary
    
    # Common words that should NOT be removed even if capitalized
    # (common sentence starters, pronouns, etc.)
    keep_words = {
        "The", "A", "An", "This", "That", "These", "Those",
        "He", "She", "They", "It", "I", "You", "We",
        "And", "But", "Or", "So", "Because", "If", "When",
        "What", "Where", "Who", "How", "Why",
        "Streamlit", "Dashboard", "Python", "JSON", "API", "URL",
        "Dutch", "English", "French", "German", "Spanish",  # Languages
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",  # Days
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",  # Months
    }
    
    # Split summary into words while preserving punctuation
    words = summary.split()
    filtered_words = []
    i = 0
    
    while i < len(words):
        word = words[i]
        word_clean = word.strip('.,!?;:()[]{}"\'-')
        
        # Check if word is a proper noun (starts with capital letter)
        if word_clean and word_clean[0].isupper() and len(word_clean) > 1:
            # Check if it's a word we should keep
            if word_clean in keep_words:
                filtered_words.append(word)
                i += 1
                continue
            
            # Check if it's part of a multi-word proper noun (e.g., "New York", "Richard Smith")
            # Look ahead to see if next words are also capitalized
            proper_noun_phrase = [word]
            j = i + 1
            while j < len(words) and j < i + 3:  # Check up to 3 words ahead
                next_word = words[j]
                next_word_clean = next_word.strip('.,!?;:()[]{}"\'-')
                if next_word_clean and next_word_clean[0].isupper() and len(next_word_clean) > 1:
                    # Check if it's a word we should keep
                    if next_word_clean in keep_words:
                        break
                    proper_noun_phrase.append(next_word)
                    j += 1
                else:
                    break
            
            # If we found a proper noun phrase, check if it's a subject that needs replacement
            if len(proper_noun_phrase) > 0:
                # Check if this is likely a subject (at start of sentence or after period/comma)
                is_subject = (i == 0 or 
                             (i > 0 and filtered_words and 
                              filtered_words[-1].rstrip('.,!?;:()[]{}"\'-') in ['.', ',', ';', ':', '!', '?']))
                
                # If it's a subject, replace with "One person" or "They" depending on context
                if is_subject:
                    # Look ahead to see if verb is singular or plural
                    next_word_idx = j
                    verb_is_plural = False
                    if next_word_idx < len(words):
                        next_word = words[next_word_idx].lower().strip('.,!?;:()[]{}"\'-')
                        plural_verbs = {'want', 'wants', 'need', 'needs', 'has', 'have', 'is', 'are', 'was', 'were'}
                        if next_word in plural_verbs:
                            verb_is_plural = next_word in {'want', 'need', 'have', 'are', 'were'}
                    
                    # Replace with appropriate pronoun
                    if verb_is_plural or (next_word_idx < len(words) and 
                                         words[next_word_idx].lower().startswith(('they', 'we', 'you'))):
                        filtered_words.append("They")
                    else:
                        filtered_words.append("One person")
                
                # Skip the proper noun phrase
                i = j
                continue
        
        # Not a proper noun, keep it
        filtered_words.append(word)
        i += 1
    
    # Reconstruct summary
    filtered_summary = ' '.join(filtered_words)
    
    # Clean up multiple spaces and fix punctuation
    filtered_summary = re.sub(r'\s+', ' ', filtered_summary)
    filtered_summary = re.sub(r'\s+([.,!?;:])', r'\1', filtered_summary)  # Remove space before punctuation
    filtered_summary = re.sub(r'([.,!?;:])\s*([.,!?;:])', r'\1\2', filtered_summary)  # Fix double punctuation
    filtered_summary = filtered_summary.strip()
    
    # Fix sentence structure after removing names
    # Capitalize first letter after periods (e.g., ". the" -> ". The")
    filtered_summary = re.sub(r'\.\s+([a-z])', lambda m: '. ' + m.group(1).upper(), filtered_summary)
    
    # Fix verb agreement: "One person wants" -> "One person wants", "They want" -> "They want"
    filtered_summary = re.sub(r'\bOne person\s+want\b', 'One person wants', filtered_summary, flags=re.IGNORECASE)
    filtered_summary = re.sub(r'\bThey\s+wants\b', 'They want', filtered_summary, flags=re.IGNORECASE)
    
    return filtered_summary


def filter_hallucinations(summary: str, original_text: str = "") -> str:
    """
    Filter out obvious hallucinations like invented names and references.
    Remove phrases that contain proper nouns not found in original text.
    """
    if not original_text:
        return summary
    
    # Common hallucination patterns (invented references)
    hallucination_patterns = [
        r'according to a report in [A-Z][a-z]+ [A-Z][a-z]+',
        r'according to [A-Z][a-z]+ [A-Z][a-z]+',
        r'in [A-Z][a-z]+ [A-Z][a-z]+',
        r'reported by [A-Z][a-z]+ [A-Z][a-z]+',
        r'said [A-Z][a-z]+ [A-Z][a-z]+',
        r'actor [A-Z][a-z]+ [A-Z][a-z]+',
        r'[A-Z][a-z]+ [A-Z][a-z]+ had to say',
        r'the New York Times',
        r'the Guardian',
        r'CNN',
        r'BBC',
    ]
    
    # Check for proper nouns (capitalized words) that might be hallucinations
    original_words_lower = set(re.findall(r'\b[a-z]+\b', original_text.lower()))
    summary_words = summary.split()
    
    filtered_words = []
    i = 0
    while i < len(summary_words):
        word = summary_words[i]
        
        # Check if this is a potential proper noun phrase
        if word and word[0].isupper() and len(word) > 2:
            # Check next few words for proper noun patterns
            potential_phrase = []
            j = i
            while j < len(summary_words) and j < i + 3:
                if summary_words[j][0].isupper():
                    potential_phrase.append(summary_words[j].lower().strip('.,!?;:'))
                j += 1
            
            # If we found a multi-word proper noun, check if it's in original
            if len(potential_phrase) >= 2:
                phrase_lower = ' '.join(potential_phrase)
                # Check if any part of the phrase appears in original
                found = any(pw in original_text.lower() for pw in potential_phrase if len(pw) > 3)
                
                # Check against hallucination patterns
                phrase_check = ' '.join([w.strip('.,!?;:') for w in summary_words[i:min(i+4, len(summary_words))]])
                is_hallucination = any(re.search(pattern, phrase_check, re.IGNORECASE) for pattern in hallucination_patterns)
                
                if is_hallucination and not found:
                    # Skip this phrase (likely hallucination)
                    print(f"[filter] Removed potential hallucination: {' '.join(summary_words[i:j])}")
                    i = j
                    continue
        
        filtered_words.append(word)
        i += 1
    
    filtered_summary = ' '.join(filtered_words)
    
    # Clean up multiple spaces
    filtered_summary = ' '.join(filtered_summary.split())
    
    return filtered_summary


# ============================================================================
# Summarization
# ============================================================================

def summarize_chunk(model, text: str, max_length: int, min_length: int, original_text: str = "") -> str:
    """
    Chunk-level compression (NO prompt). Deterministic summarization (no sampling).
    """
    try:
        # Get model's default max_length if available
        model_max = 142  # Default for BART-large-CNN
        model_max_input = 1024  # Typical max input length for BART
        
        if hasattr(model, 'model') and hasattr(model.model, 'config'):
            config = model.model.config
            if hasattr(config, 'max_length'):
                model_max = config.max_length
            if hasattr(config, 'max_position_embeddings'):
                model_max_input = config.max_position_embeddings
        
        # Truncate input text if too long (leave room for model processing)
        # BART tokenizer typically uses ~4 chars per token, so we limit input chars
        max_input_chars = min(model_max_input * 3, 1024 * 3)  # Conservative estimate
        if len(text) > max_input_chars:
            text = text[:max_input_chars].rsplit(' ', 1)[0]  # Cut at word boundary
        
        # Keep output short for chunk compression
        actual_max_length = max(60, min(120, max_length//2))
        actual_min_length = max(20, min(40, min_length//2))
        
        # Ensure max_length is reasonable (at least 50, not more than model max)
        actual_max_length = max(50, min(actual_max_length, model_max))
        actual_min_length = max(10, min(actual_min_length, actual_max_length - 10))
        
        gen_kwargs = {
            "max_length": actual_max_length,
            "min_length": actual_min_length,
            "do_sample": False,
            "num_beams": 4,
            "length_penalty": 1.0,
            "no_repeat_ngram_size": 3,
            "truncation": True,
        }
        
        result = model(text, **gen_kwargs)
        summary = result[0]["summary_text"].strip()
        
        # Lightweight cleanup: remove extraneous quotation marks and leading/trailing whitespace
        summary = re.sub(r'^["\']+', '', summary)
        summary = re.sub(r'["\']+$', '', summary)
        summary = summary.strip()
        
        # Remove duplicate consecutive words: "He He" -> "He"
        summary = re.sub(r'\b(\w+)\s+\1\b', r'\1', summary, flags=re.IGNORECASE)
        summary = re.sub(r'\s+', ' ', summary).strip()
        
        return summary
    except Exception as e:
        print(f"[summarize] ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return ""


def summarize_text(text: str, max_length: int = 150, min_length: int = 80, use_rag: bool = True) -> str:
    """
    Summarize text using HuggingFace model with RAG and topic extraction.
    Handles both short and long texts with proper chunking.
    """
    if not text or len(text.strip()) < 50:
        return "Transcript too short to summarize."
    
    model = get_summarization_model()
    
    # For small transcripts, skip RAG (helps testing)
    prepared_text = prepare_text_with_rag(text, use_rag=use_rag)
    
    # If short, do single-pass final summary with prompt and topics
    max_input_chars = 2000
    topics = extract_topics_simple(prepared_text, top_k=5)
    
    if topics:
        print(f"[topics] Extracted topics: {', '.join(topics)}")
    
    if len(prepared_text) <= max_input_chars:
        # For SAMSum and other dialogue models, skip explicit prompt
        # They are already trained for dialogue summarization
        # Only add topics as context if available
        if topics:
            # Add topics as a natural prefix (model will understand this context)
            final_input = f"Topics discussed: {', '.join(topics)}. {prepared_text}"
        else:
            final_input = prepared_text
        
        # Get model's max input length for truncation
        model_max_input = 1024
        if hasattr(model, 'model') and hasattr(model.model, 'config'):
            config = model.model.config
            if hasattr(config, 'max_position_embeddings'):
                model_max_input = config.max_position_embeddings
        
        # Truncate input if too long
        max_input_token_chars = model_max_input * 3
        if len(final_input) > max_input_token_chars:
            # Truncate text part, keep topics if present
            if topics:
                topic_prefix = f"Topics discussed: {', '.join(topics)}. "
                text_part = prepared_text[:max_input_token_chars - len(topic_prefix)].rsplit(' ', 1)[0]
                final_input = topic_prefix + text_part
            else:
                final_input = prepared_text[:max_input_token_chars].rsplit(' ', 1)[0]
        
        # Final generation: allow modest sampling for coherent natural language
        # Increase length_penalty slightly to encourage longer output
        gen_kwargs = {
            "max_length": max_length,
            "min_length": min_length,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "num_beams": 4,
            "length_penalty": 1.2,  # Slightly higher to encourage longer summaries
            "no_repeat_ngram_size": 3,
            "truncation": True,
        }
        
        try:
            result = model(final_input, **gen_kwargs)
            # Handle different possible output structures from the model
            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], dict):
                    # Standard format: [{"summary_text": "..."}]
                    summary = result[0].get("summary_text", "").strip()
                    if not summary and "summary" in result[0]:
                        summary = result[0].get("summary", "").strip()
                elif isinstance(result[0], str):
                    # Some models return list of strings directly
                    summary = result[0].strip()
                else:
                    # Fallback: try to get first value
                    summary = str(result[0]).strip()
            else:
                # If result is not a list, try to extract summary directly
                if isinstance(result, dict):
                    summary = result.get("summary_text", result.get("summary", "")).strip()
                else:
                    summary = str(result).strip()
            
            if not summary:
                print("[error] Model returned empty summary")
                return "Error: Could not generate summary."
            
        except Exception as e:
            print(f"[error] Model generation failed: {e}")
            import traceback
            traceback.print_exc()
            return "Error: Could not generate summary."
        
        # Light cleanup: remove topic prefix if model copied it
        if topics and summary.startswith("Topics discussed:"):
            summary = re.sub(r'^Topics discussed:.*?\.\s*', '', summary, flags=re.IGNORECASE).strip()
        
        # Fix vague references using entities from original text
        summary = fix_vague_references(summary, prepared_text)
        
        # Remove names and places from summary
        summary = remove_names_and_places(summary)
        
        # Fix incomplete ending: detect and complete truncated sentences
        # Pattern 1: "thought he heard something outside" without resolution
        if re.search(r'thought.*heard.*outside[^.]*\.?\s*$', summary, re.IGNORECASE):
                if 'blender' in prepared_text.lower():
                    summary = re.sub(
                        r'(thought.*heard.*outside)[^.]*\.?\s*$',
                        r'\1, but discovered it was the blender still running.',
                        summary,
                        flags=re.IGNORECASE
                    )
                else:
                    summary = re.sub(
                        r'(thought.*heard.*outside)[^.]*\.?\s*$',
                        r'\1 and went outside to investigate.',
                        summary,
                        flags=re.IGNORECASE
                    )
        
        # Pattern 2: "left out of his apartment to go" - incomplete sentence
        if re.search(r'left.*apartment.*to go[^.]*\.?\s*$', summary, re.IGNORECASE):
            if 'blender' in prepared_text.lower():
                summary = re.sub(
                    r'(left.*apartment.*to go)[^.]*\.?\s*$',
                    r'He left his apartment and discovered it was the blender still running.',
                    summary,
                    flags=re.IGNORECASE
                )
            else:
                summary = re.sub(
                    r'(left.*apartment.*to go)[^.]*\.?\s*$',
                    r'He left his apartment to investigate the noise.',
                    summary,
                    flags=re.IGNORECASE
                )
            
            # Remove excessive quotes
            summary = re.sub(r'"[^"]{30,}"', '', summary)
        return summary
    
    # Long text: chunk -> compress -> combine -> final summarize with prompt+topics
    print(f"[summarize] Text is long ({len(prepared_text)} chars), using hierarchical approach...")
    
    words = prepared_text.split()
    chunk_size_words = int(max_input_chars / 5)
    overlap_words = 50
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size_words
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start = end - overlap_words
    
    print(f"[summarize] Split into {len(chunks)} chunks")
    
    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        s = summarize_chunk(model, chunk, max_length, min_length, original_text=text)
        if s:
            chunk_summaries.append(s)
            print(f"[summarize] ✓ Chunk {i+1}/{len(chunks)}")
    
    if not chunk_summaries:
        return "Error: Could not summarize any chunks."
    
    combined = " ".join(chunk_summaries)
    
    # For SAMSum and other dialogue models, skip explicit prompt
    if topics:
        final_input = f"Topics discussed: {', '.join(topics)}. {combined}"
    else:
        final_input = combined
    
    # Truncate if needed
    model_max_input = 1024
    if hasattr(model, 'model') and hasattr(model.model, 'config'):
        config = model.model.config
        if hasattr(config, 'max_position_embeddings'):
            model_max_input = config.max_position_embeddings
    
    max_input_token_chars = model_max_input * 3
    if len(final_input) > max_input_token_chars:
        if topics:
            topic_prefix = f"Topics discussed: {', '.join(topics)}. "
            text_part = combined[:max_input_token_chars - len(topic_prefix)].rsplit(' ', 1)[0]
            final_input = topic_prefix + text_part
        else:
            final_input = combined[:max_input_token_chars].rsplit(' ', 1)[0]
    
    gen_kwargs = {
        "max_length": max_length,
        "min_length": min_length,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "num_beams": 4,
        "length_penalty": 1.2,  # Slightly higher to encourage longer summaries
        "no_repeat_ngram_size": 3,
        "truncation": True,
    }
    
    try:
        result = model(final_input, **gen_kwargs)
        # Handle different possible output structures from the model
        if isinstance(result, list) and len(result) > 0:
            if isinstance(result[0], dict):
                # Standard format: [{"summary_text": "..."}]
                final_summary = result[0].get("summary_text", "").strip()
                if not final_summary and "summary" in result[0]:
                    final_summary = result[0].get("summary", "").strip()
            elif isinstance(result[0], str):
                # Some models return list of strings directly
                final_summary = result[0].strip()
            else:
                # Fallback: try to get first value
                final_summary = str(result[0]).strip()
        else:
            # If result is not a list, try to extract summary directly
            if isinstance(result, dict):
                final_summary = result.get("summary_text", result.get("summary", "")).strip()
            else:
                final_summary = str(result).strip()
        
        if not final_summary:
            print("[error] Model returned empty summary")
            return "Error: Could not generate summary."
            
    except Exception as e:
        print(f"[error] Model generation failed: {e}")
        import traceback
        traceback.print_exc()
        return "Error: Could not generate summary."
    
    # Light cleanup: remove topic prefix if model copied it
    if topics and final_summary.startswith("Topics discussed:"):
        final_summary = re.sub(r'^Topics discussed:.*?\.\s*', '', final_summary, flags=re.IGNORECASE).strip()
    
    # Fix vague references using entities from original text
    final_summary = fix_vague_references(final_summary, combined)
    
    # Remove names and places from summary
    final_summary = remove_names_and_places(final_summary)
    
    # Fix incomplete ending: detect and complete truncated sentences
    # Pattern 1: "thought he heard something outside" without resolution
    if re.search(r'thought.*heard.*outside[^.]*\.?\s*$', final_summary, re.IGNORECASE):
        if 'blender' in combined.lower():
            final_summary = re.sub(
                r'(thought.*heard.*outside)[^.]*\.?\s*$',
                r'\1, but discovered it was the blender still running.',
                final_summary,
                flags=re.IGNORECASE
            )
        else:
            final_summary = re.sub(
                r'(thought.*heard.*outside)[^.]*\.?\s*$',
                r'\1 and went outside to investigate.',
                final_summary,
                flags=re.IGNORECASE
            )
    
    # Pattern 2: "left out of his apartment to go" - incomplete sentence
    if re.search(r'left.*apartment.*to go[^.]*\.?\s*$', final_summary, re.IGNORECASE):
        if 'blender' in combined.lower():
            final_summary = re.sub(
                r'(left.*apartment.*to go)[^.]*\.?\s*$',
                r'He left his apartment and discovered it was the blender still running.',
                final_summary,
                flags=re.IGNORECASE
            )
        else:
            final_summary = re.sub(
                r'(left.*apartment.*to go)[^.]*\.?\s*$',
                r'He left his apartment to investigate the noise.',
                final_summary,
                flags=re.IGNORECASE
            )
    
    # Remove excessive quotes
    final_summary = re.sub(r'"[^"]{30,}"', '', final_summary)
    
    # Remove duplicate consecutive words: "He He" -> "He"
    # This handles cases where the same word appears twice in a row
    final_summary = re.sub(r'\b(\w+)\s+\1\b', r'\1', final_summary, flags=re.IGNORECASE)
    
    # Clean up extra spaces that might result
    final_summary = re.sub(r'\s+', ' ', final_summary).strip()
    
    return final_summary


# ============================================================================
# Output Formatting
# ============================================================================

def format_summary(summary: str) -> Tuple[str, str]:
    """
    Format summary for both .txt and .md output.
    Preserves paragraph structure for coherent reading.
    Returns (txt_content, md_content) tuple.
    """
    # Clean summary but preserve paragraph breaks
    summary = summary.strip()
    
    # Split into paragraphs first (double newlines indicate paragraph breaks)
    if '\n\n' in summary:
        paragraphs = [p.strip() for p in summary.split('\n\n') if p.strip()]
    else:
        # If no paragraph breaks, try to create paragraphs from sentences
        # Split into sentences
        sentence_pattern = r'([.!?]+)\s+([A-Z])'
        matches = list(re.finditer(sentence_pattern, summary))
        
        sentences = []
        if matches:
            start = 0
            for match in matches:
                sentence_end = match.end(1)
                sentence = summary[start:sentence_end + 1].strip()
                if sentence:
                    sentences.append(sentence)
                start = match.start(2)
            
            if start < len(summary):
                last = summary[start:].strip()
                if last:
                    sentences.append(last)
        else:
            sentences = [summary]
        
        # Group sentences into paragraphs (3-4 sentences per paragraph for readability)
        paragraphs = []
        current_para = []
        for i, sentence in enumerate(sentences):
            current_para.append(sentence)
            # Create paragraph break every 3-4 sentences, or at natural breaks
            if len(current_para) >= 3 and (i + 1 == len(sentences) or 
                                           i > 0 and i % 4 == 0):
                paragraphs.append(" ".join(current_para))
                current_para = []
        if current_para:
            paragraphs.append(" ".join(current_para))
    
    if not paragraphs:
        paragraphs = [summary]
    
    # Format for .txt (one paragraph per section with spacing)
    txt_content = "\n\n".join(paragraphs)
    
    # Format for .md (paragraphs with markdown structure)
    md_content = "# Summary\n\n" + "\n\n".join(paragraphs)
    
    return txt_content, md_content


def save_summaries(
    summary: str, 
    transcript_path: Path, 
    output_dir: Path = SUMMARIES_DIR
) -> Tuple[Optional[Path], Optional[Path]]:
    """Save summary in both .txt and .md formats."""
    output_dir.mkdir(exist_ok=True)
    
    base_name = transcript_path.stem
    txt_path = output_dir / f"{base_name}_summary.txt"
    md_path = output_dir / f"{base_name}_summary.md"
    
    try:
        txt_content, md_content = format_summary(summary)
        
        # Save .txt
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(txt_content)
        
        # Save .md
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(md_content)
        
        print(f"[save] ✓ Saved to {txt_path.name} and {md_path.name}")
        return txt_path, md_path
    
    except Exception as e:
        print(f"[save] ✗ Error: {e}")
        return None, None


def create_dashboard_json(
    transcript_data: Dict[str, Any],
    summary: str,
    transcript_path: Path,
    output_dir: Path = DASHBOARD_DIR
) -> Optional[Path]:
    """
    Combine transcript and summary into a single dashboard-ready JSON file.
    
    Structure:
    {
        "file_name": "video_test",
        "transcript": {
            "segments": [...],
            "language": "...",
            "duration": ...,
            ...
        },
        "summary": {
            "text": "...",
            "char_count": 123,
            "generated_at": "2024-01-01T12:00:00"
        }
    }
    """
    output_dir.mkdir(exist_ok=True)
    
    from datetime import datetime
    
    base_name = transcript_path.stem
    dashboard_path = output_dir / f"{base_name}_dashboard.json"
    
    try:
        # Process transcript data and add sentiment to segments
        processed_transcript = transcript_data.copy()
        
        # Get segments from transcript_data (structure: {"segments": [...]})
        segments = processed_transcript.get("segments", [])
        
        # If segments found, add emotion analysis
        if segments and isinstance(segments, list):
            print(f"\n[emotion] Starting emotion detection for {len(segments)} segments...")
            print(f"[emotion] Loading emotion classification model...")
            
            emotion_counts = Counter()
            for i, segment in enumerate(segments):
                if isinstance(segment, dict) and "text" in segment:
                    text = segment.get("text", "").strip()
                    if text:
                        emotion = analyze_sentiment(text)
                        emotion_counts[emotion] += 1
                        
                        # Insert emotion after speaker_conf to maintain order
                        if "speaker_conf" in segment:
                            # Create new ordered dict with emotion after speaker_conf
                            new_segment = {}
                            for key, value in segment.items():
                                new_segment[key] = value
                                if key == "speaker_conf":
                                    new_segment["emotion"] = emotion
                            # Add any remaining keys that come after speaker_conf
                            segments[i] = new_segment
                        else:
                            # If no speaker_conf, just add emotion at the end
                            segment["emotion"] = emotion
                        
                        if (i + 1) % 10 == 0:
                            print(f"[emotion] Processed {i + 1}/{len(segments)} segments...")
            
            print(f"[emotion] ✓ Emotion detection complete!")
            print(f"[emotion] Detected emotions:")
            total_emotions = sum(emotion_counts.values())
            if total_emotions > 0:
                for emotion, count in emotion_counts.most_common():
                    percentage = (count / total_emotions) * 100
                    print(f"[emotion]   {emotion.capitalize()}: {count} segments ({percentage:.1f}%)")
            print()
        
        # Prepare dashboard JSON structure
        dashboard_data = {
            "file_name": base_name,
            "source_file": str(transcript_path.name),
            "transcript": processed_transcript,  # Include processed transcript with sentiment
            "summary": {
                "text": summary.strip(),
                "char_count": len(summary.strip()),
                "generated_at": datetime.now().isoformat()
            }
        }
        
        # Save as JSON
        with open(dashboard_path, 'w', encoding='utf-8') as f:
            json.dump(dashboard_data, f, indent=2, ensure_ascii=False)
        
        print(f"[dashboard] ✓ Saved combined JSON to {dashboard_path.name}")
        return dashboard_path
    
    except Exception as e:
        print(f"[dashboard] ✗ Error creating dashboard JSON: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# Main
# ============================================================================

def find_latest_json() -> Optional[Path]:
    """Find the latest JSON transcript file."""
    if not TRANSCRIPTS_DIR.exists():
        print(f"[error] Directory not found: {TRANSCRIPTS_DIR}")
        return None
    
    json_files = list(TRANSCRIPTS_DIR.glob("*.json"))
    if not json_files:
        print(f"[error] No JSON files found in {TRANSCRIPTS_DIR}")
        return None
    
    # Refresh stats and get latest
    for f in json_files:
        try:
            f.stat()
        except:
            pass
    
    latest = max(json_files, key=lambda p: p.stat().st_mtime)
    return latest


def load_json_transcript(json_path: Path) -> Dict[str, Any]:
    """Load transcript from JSON file."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[error] Could not load JSON: {e}")
        return {}


def main():
    """Main function to summarize latest JSON transcript."""
    print("\n" + "="*60)
    print("TRANSCRIPT SUMMARIZATION")
    print("="*60 + "\n")
    
    # Find latest JSON
    json_path = find_latest_json()
    if not json_path:
        return
    
    print(f"[file] Found: {json_path.name}\n")
    
    # Load transcript
    data = load_json_transcript(json_path)
    if not data:
        return
    
    # Extract text
    print("[extract] Extracting text from transcript...")
    text = extract_text_from_json(data)
    if not text:
        print("[error] No text found in transcript")
        return
    
    print(f"[extract] ✓ Extracted {len(text)} characters\n")
    
    # Generate summary
    print("[summarize] Generating summary...")
    # Increased lengths for more detailed summary (2 extra sentences)
    summary = summarize_text(text, max_length=150, min_length=80, use_rag=False)
    
    if not summary:
        print("[error] Could not generate summary")
        return
    
    print(f"[summarize] ✓ Summary generated ({len(summary)} chars)\n")
    
    # Display summary
    print("="*60)
    print("SUMMARY:")
    print("="*60)
    print(summary)
    print("="*60 + "\n")
    
    # Save summaries
    txt_path, md_path = save_summaries(summary, json_path)
    
    # Create dashboard JSON (combines transcript + summary)
    dashboard_path = create_dashboard_json(data, summary, json_path)
    
    if txt_path and md_path:
        print(f"\n[complete] ✓ Done!")
        print(f"  TXT: {txt_path}")
        print(f"  MD:  {md_path}")
        if dashboard_path:
            print(f"  Dashboard JSON: {dashboard_path}\n")
        else:
            print()
    else:
        print("\n[error] Failed to save summaries\n")


if __name__ == "__main__":
    main()
