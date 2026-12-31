READMEAG

Introduction to Ollama: https://www.youtube.com/watch?v=5RIOQuHOihY<br/>
Intro to Large Language Models: https://www.youtube.com/watch?v=zjkBMFhNj_g&t=78s<br/>
Chroma DB Link: https://www.youtube.com/watch?v=qn738hVKJe4<br/>
PyMuPDF Tutorials: https://www.youtube.com/watch?v=G0PApj7YPBo<br/>
RAG Introduction: https://www.youtube.com/watch?v=T-D1OfcDW1M<br/>

How to run the code:<br/><br/>

1. Download the code locally to your laptop from Github<br/>
2. Install Python<br/>
3. Use the Virtual Environment to run the code<br/>
    python -m venv venv<br/>
    source venv/bin/activate<br/>
    pip install -r requirements.txt<br/>

4. Run the code as follows<br/>
    python3 test_ollama.py<br/>
    python3 test_chromadb.py<br/>
    python3 test_pdf_chromadb.py<br/>

Ask the ASHA assistant a question:<br/><br/>

1. Install Ollama and download the two models (needs internet once)<br/>
    ollama pull qwen3.5:4b<br/>
    ollama pull nomic-embed-text<br/>
2. Build the database (once, and again whenever a PDF is added to the data folder)<br/>
    python build_database.py<br/>
3. Ask a question<br/>
    python ask.py "For how many days should zinc be given?"<br/>
4. Or open the chat screen in your browser (press Ctrl+C in Terminal to stop it)<br/>
    streamlit run app.py<br/>


Animated Explainer: https://claude.ai/artifact/8jhZMGaNaVziEB4GGtPHG8

