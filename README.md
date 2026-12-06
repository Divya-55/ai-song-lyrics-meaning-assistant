# AI Song Lyrics & Meaning Assistant

## Project Overview

The AI Song Lyrics & Meaning Assistant is a Streamlit-based application that extracts lyrics from YouTube videos with available captions, explains the overall meaning of the song, and answers questions based on the lyrics using Generative AI.

The project uses Retrieval-Augmented Generation (RAG) to retrieve relevant parts of the lyrics and generate context-based answers.

## Problem Statement

While listening to songs on YouTube, lyrics are not always available or convenient to follow. Searching for lyrics separately can interrupt the listening experience.

This project aims to provide a simple application where users can retrieve song lyrics, understand their meaning, and ask questions about the song in one place.

## Features

- **Lyrics Extraction:** Fetches lyrics from YouTube videos using available captions.
- **Song Meaning:** Generates a short explanation of the song using Gemini.
- **Question Answering:** Allows users to ask questions about the song.
- **RAG-based Retrieval:** Retrieves relevant lyric segments to provide context-based answers.
- **Interactive Interface:** Built using Streamlit.

### Application Interface
![Application Interface](screenshots/app_interface.png)

### Extracted Lyrics
![Extracted Lyrics](screenshots/lyrics.png)

### Song Meaning and Question Answering
![Song Meaning and Question Answering](screenshots/song_meaning_and_answer.png)

## Technologies Used

- Python
- Streamlit
- YouTube Transcript API
- Google Gemini 2.5 Flash
- Sentence Transformers
- ChromaDB
- LangChain Text Splitters

## Project Workflow

1. User provides a YouTube video URL.
2. The application extracts the YouTube video ID.
3. YouTube Transcript API fetches the available captions.
4. The extracted lyrics are displayed in the application.
5. Gemini generates a short explanation of the song's meaning.
6. The lyrics are divided into smaller chunks using Recursive Character Text Splitter.
7. Sentence Transformers converts the chunks into numerical embeddings.
8. The embeddings and corresponding lyrics are stored in ChromaDB.
9. When the user asks a question, it is converted into an embedding.
10. ChromaDB retrieves the three most relevant lyric chunks.
11. Gemini generates an answer using the retrieved lyrics as context.

## RAG Implementation

The project follows a Retrieval-Augmented Generation approach:

**Lyrics → Chunking → Embeddings → ChromaDB → Retrieval → Gemini Response**

- **Chunking:** Splits lyrics into smaller text segments.
- **Embedding Model:** `all-MiniLM-L6-v2`
- **Vector Database:** ChromaDB
- **Retrieval:** Retrieves the top 3 relevant chunks based on the user's question.
- **LLM:** Gemini 2.5 Flash generates the final answer using the retrieved context.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-song-lyrics-meaning-assistant.git
```

### 2. Navigate to the project folder

```bash
cd ai-song-lyrics-meaning-assistant
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a file named `secrets.toml` inside the `.streamlit` folder.

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

Make sure this file is included in `.gitignore` and is never uploaded to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

## Limitations

- Supports YouTube videos with available captions or transcripts.
- Requires an active Gemini API key.
- Song meaning and question answers are AI-generated and may not always represent the intended interpretation.




Data Science | Machine Learning | Generative AI
