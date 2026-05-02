import pytest
import numpy as np
from src.evaluator import LLMEvaluator

def test_similarity_calculation():
    """Verifica que la normalizacion permita una similitud alta en frases permutadas."""
    evaluator = LLMEvaluator()
    ref = "El cielo es azul por la dispersión de Rayleigh."
    cand = "La dispersión de Rayleigh hace que el cielo sea azul."
    score = evaluator.get_semantic_similarity(ref, cand)
    
    # Con el filtrado de stop words, el score deberia subir considerablemente
    print(f"\nSimilarity Score: {score:.4f}")
    assert score > 0.65

def test_hallucination_detection():
    """Valida la deteccion de entidades no presentes en el contexto."""
    evaluator = LLMEvaluator()
    context = "La capital de Francia es París."
    response = "La capital de Francia es Roma."
    
    result = evaluator.detect_hallucinations(context, response)
    # 'roma' debe ser capturado como termino alucinado
    assert "roma" in result['new_terms_detected']
    assert result['hallucination_score'] < 1.0

def test_normalization_integrity():
    """Prueba que el normalizador elimine ruido pero mantenga semantica."""
    evaluator = LLMEvaluator()
    text = "¡La IA, en el 2026, será increíble!"
    expected = "ia 2026 sera increible"
    assert evaluator._normalize(text) == expected
