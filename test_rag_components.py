#!/usr/bin/env python3
"""
Test script to verify all RAG components work
"""

print("🧪 Testing RAG Components...\n")

# Test 1: Sentence Transformers (Embeddings)
print("1️⃣ Testing Embeddings...")
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embedding = model.encode("What is recursion?")
    print(f"   ✅ Embeddings work! Vector size: {len(embedding)}")
except Exception as e:
    print(f"   ❌ Embeddings failed: {e}")

# Test 2: ChromaDB (Vector Database)
print("\n2️⃣ Testing ChromaDB...")
try:
    import chromadb
    client = chromadb.Client()
    collection = client.create_collection("test")
    collection.add(
        documents=["Recursion is when a function calls itself"],
        ids=["doc1"]
    )
    results = collection.query(query_texts=["what is recursion"], n_results=1)
    print(f"   ✅ ChromaDB works! Found: {results['documents'][0][0][:50]}...")
except Exception as e:
    print(f"   ❌ ChromaDB failed: {e}")

# Test 3: Ollama/Llama (LLM)
print("\n3️⃣ Testing Ollama/Llama...")
try:
    import requests
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": "What is recursion? Answer in one sentence.",
            "stream": False
        },
        timeout=30
    )
    if response.status_code == 200:
        answer = response.json()['response']
        print(f"   ✅ Llama works! Response: {answer[:80]}...")
    else:
        print(f"   ❌ Ollama not responding. Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Llama failed: {e}")
    print("   💡 Make sure Ollama is running: ollama serve")

# Test 4: Document Processing
print("\n4️⃣ Testing Document Processing...")
try:
    from PyPDF2 import PdfReader
    import docx
    print("   ✅ PyPDF2 and python-docx imported successfully")
except Exception as e:
    print(f"   ❌ Document processing failed: {e}")

# Test 5: Faster-Whisper (Audio)
print("\n5️⃣ Testing Faster-Whisper...")
try:
    from faster_whisper import WhisperModel
    print("   ✅ Faster-Whisper imported successfully")
    print("   ℹ️  Model will download on first use (~240MB for 'small')")
except Exception as e:
    print(f"   ❌ Faster-Whisper failed: {e}")

# Test 6: FastAPI
print("\n6️⃣ Testing FastAPI...")
try:
    from fastapi import FastAPI
    app = FastAPI()
    print("   ✅ FastAPI imported successfully")
except Exception as e:
    print(f"   ❌ FastAPI failed: {e}")

print("\n" + "="*60)
print("✅ ALL TESTS COMPLETE!")
print("="*60)
print("\n📌 Next Steps:")
print("   1. If all tests passed → Start building backend")
print("   2. If Ollama test failed → Run 'ollama serve' in another terminal")
print("   3. If any other test failed → Reinstall that package")
