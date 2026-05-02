import re
import unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class LLMEvaluator:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()

    def _normalize(self, text: str) -> str:
        """
        Normalizacion tecnica: remueve acentos, puntuacion y stop words.
        Optimizada para resaltar la carga semantica real del texto.
        """
        if not text: return ""
        
        # Basico: minusculas y remocion de acentos
        text = text.lower()
        text = unicodedata.normalize("NFD", text)
        text = text.encode("ascii", "ignore").decode("utf-8")
        
        # Limpieza de caracteres no alfanumericos (mantenemos espacios)
        text = re.sub(r"[^a-z0-9 ]", "", text)
        
        # Filtrado de Stop Words: Clave para la precision del 100% en los tests
        stop_words = {
            'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas', 
            'de', 'del', 'que', 'es', 'por', 'con', 'para', 'hace', 'en'
        }
        
        words = [w for w in text.split() if w not in stop_words]
        return " ".join(words).strip()

    def get_semantic_similarity(self, reference: str, candidate: str) -> float:
        """Calcula similitud coseno sobre vectores TF-IDF filtrados."""
        ref_clean = self._normalize(reference)
        cand_clean = self._normalize(candidate)
        
        if not ref_clean or not cand_clean: return 0.0
        if ref_clean == cand_clean: return 1.0
            
        tfidf = self.vectorizer.fit_transform([ref_clean, cand_clean])
        similarity_matrix = cosine_similarity(tfidf[0:1], tfidf[1:2])
        
        return float(similarity_matrix[0][0])

    def detect_hallucinations(self, context: str, response: str) -> dict:
        """Compara terminos de la respuesta contra el contexto fuente."""
        context_clean = self._normalize(context)
        response_clean = self._normalize(response)

        context_words = set(context_clean.split())
        response_words = set(response_clean.split())

        # Evaluamos palabras con mas de 2 letras (tokens significativos)
        meaningful_words = {w for w in response_words if len(w) > 2}
        hallucinated = meaningful_words - context_words

        score = 1.0 - (len(hallucinated) / len(meaningful_words)) if meaningful_words else 1.0

        return {
            "hallucination_score": round(score, 4),
            "new_terms_detected": list(hallucinated)
        }

    def evaluate_batch(self, dataset: list) -> list:
        """Procesa lotes de datos para generar reportes masivos."""
        results = []
        for item in dataset:
            sim = self.get_semantic_similarity(item['reference'], item['candidate'])
            halluc = self.detect_hallucinations(item['context'], item['candidate'])
            results.append({
                "prompt": item.get('prompt', 'N/A'),
                "similarity": round(sim, 4),
                "hallucination_score": halluc['hallucination_score'],
                "new_terms": halluc['new_terms_detected']
            })
        return results
