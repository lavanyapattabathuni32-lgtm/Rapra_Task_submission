# How to run

1. Create and activate virtual environment:
   - macOS/Linux:
     python3 -m venv venv
     source venv/bin/activate
   - Windows PowerShell:
     python -m venv venv
     .\venv\Scripts\Activate.ps1
   - Windows CMD:
     .\venv\Scripts\activate.bat

2. Install packages:
   pip install -r requirements.txt

3. Run RAG (BM25, no LLM):
   python src/rag_answer.py --method bm25 --use_llm false
   Output: submissions/rag_answers.json

4. Train classifier & write test predictions:
   python src/train.py
   Output: submissions/sentiment_test_predictions.csv
