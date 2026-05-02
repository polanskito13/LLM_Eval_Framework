import pandas as pd
from src.evaluator import LLMEvaluator

def run_evaluation_demo():
    print("--- LLM Evaluation Framework: QA Audit Demo ---")
    evaluator = LLMEvaluator()

    # Dataset de prueba: Casos reales de evaluacion
    data = [
        {
            "prompt": "Explica la fotosintesis",
            "context": "La fotosintesis convierte luz solar en energia quimica.",
            "reference": "La fotosintesis usa luz solar para crear energia.",
            "candidate": "La fotosintesis transforma la luz del sol en energia quimica."
        },
        {
            "prompt": "Capital de Italia",
            "context": "Roma es la capital y ciudad mas poblada de Italia.",
            "reference": "La capital de Italia es Roma.",
            "candidate": "La capital de Italia es Milan." # Alucinacion deliberada
        },
        {
            "prompt": "Seguridad en la red",
            "context": "El protocolo HTTPS cifra la comunicacion.",
            "reference": "HTTPS asegura los datos mediante cifrado.",
            "candidate": "El protocolo HTTPS cifra la comunicacion web."
        }
    ]

    # Procesar lote
    print("\nEjecutando evaluacion sobre el dataset...")
    results = evaluator.evaluate_batch(data)

    # Crear y guardar reporte
    df = pd.DataFrame(results)
    df.to_csv("llm_quality_report.csv", index=False)
    
    print("\nResumen del Reporte:")
    print(df[["prompt", "similarity", "hallucination_score"]])
    print("\n✅ Auditoria completada. Reporte guardado como 'llm_quality_report.csv'")

if __name__ == "__main__":
    run_evaluation_demo()
