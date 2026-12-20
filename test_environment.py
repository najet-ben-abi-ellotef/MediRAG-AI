
import sys

print("Python:", sys.version)
print("Interpreter:", sys.executable)

libraries = [
    "streamlit",
    "fitz",
    "sentence_transformers",
    "chromadb",
    "langchain",
    "langchain_chroma",
    "langchain_ollama",
    "dotenv"
]

for library in libraries:
    try:
        __import__(library)
        print(f"[OK] {library}")
    except ImportError as error:
        print(f"[ERROR] {library}: {error}")
