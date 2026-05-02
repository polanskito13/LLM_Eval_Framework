# LLM Evaluation Framework
A technical framework for automated quality assurance and hallucination detection in Large Language Model responses.

## Technical Highlights
- **Semantic Scoring:** TF-IDF based cosine similarity with advanced text normalization.
- **Hallucination Engine:** Recall-based factual verification against source context.
- **Noise Reduction:** Custom stop-word filtering for enhanced semantic precision.
- **Data Auditing:** Batch processing and CSV reporting using Pandas.

## Quick Start
```bash
pip install -r requirements.txt
python main.py
python -m pytest
```

## Repository Structure
- src/: Core logic for NLP normalization and similarity metrics.
- tests/: Suite of tests for semantic and factual accuracy.
- main.py: Batch processing demonstration and report generation.

## Author
Developed by polanskito13 - AI Engineering Portfolio.
