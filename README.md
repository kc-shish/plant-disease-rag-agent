# Plant Disease RAG Agent

An agent that detects plant diseases from leaf images and answers agriculture questions with a retrieval-augmented chatbot.

## Tech stack
PyTorch (EfficientNet-B0), LangGraph, LangChain, FAISS, Groq LLM, FastAPI, Docker

## Run with Docker
Create a .env file with your Groq key:

    GROQ_API_KEY=your_key_here

Build and run:

    docker build -t kcshish/rag_based_disease_prediction_api .
    docker run -p 8000:8000 --env-file .env kcshish/rag_based_disease_prediction_api

Open http://localhost:8000/docs to try the API.
