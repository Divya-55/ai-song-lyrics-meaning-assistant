# ==========================================================
# AI Song Lyrics & Meaning Assistant

# FEATURES:

# 1. Streamlit UI
# 2. YouTube Transcript Extraction
# 3. Chunking
# 4. Embeddings
# 5. ChromaDB
# 6. RAG Retrieval
# 7. Gemini Answering
# 8. Song Summary

# ==========================================================


import streamlit as st

# Used to fetch YouTube transcripts
from youtube_transcript_api import YouTubeTranscriptApi

# Used to extract video ID from URL
from urllib.parse import urlparse, parse_qs

# Used for splitting lyrics into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Used for generating text embeddings
from sentence_transformers import SentenceTransformer

# Used as vector database
import chromadb

# Used for Gemini AI
import google.generativeai as genai


# ----------------------------------------------------------
# Gemini Setup
# ----------------------------------------------------------

genai.configure(
    api_key="API KEY"
)

model = genai.GenerativeModel(
    "gemini-2.5-flash"
)



# ----------------------------------------------------------
# Function 1
# Extract Video ID
# ----------------------------------------------------------

def get_video_id(url):
    """
    Extract YouTube Video ID from URL

    Example:
    https://www.youtube.com/watch?v=abc123

    Returns:
    abc123
    """

    parsed_url = urlparse(url)

    # Short YouTube URL
    if parsed_url.hostname == "youtu.be":
        return parsed_url.path[1:]

    # Standard YouTube URL
    if parsed_url.hostname in [
        "youtube.com",
        "www.youtube.com"
    ]:
        return parse_qs(
            parsed_url.query
        )["v"][0]

    return None


# ----------------------------------------------------------
# Function 2
# Fetch Transcript
# ----------------------------------------------------------

def get_transcript(video_id):
    """
    Fetch transcript from YouTube.

    Input:
        video_id

    Output:
        Complete transcript text
    """

    ytt_api = YouTubeTranscriptApi()

    transcript = ytt_api.fetch(video_id)

    full_text = "\n".join(
        [item.text for item in transcript]
    )

    return full_text


# ----------------------------------------------------------
# Function 3
# Chunk Lyrics
# ----------------------------------------------------------

def chunk_lyrics(lyrics):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    chunks = splitter.split_text(
        lyrics
    )

    return chunks


# ----------------------------------------------------------
# Load Embedding Model
# ----------------------------------------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ----------------------------------------------------------
# Function 4
# Create Embeddings
# ----------------------------------------------------------

def create_embeddings(chunks):

    embeddings = embedding_model.encode(
        chunks
    )

    return embeddings




# ----------------------------------------------------------
# Function 5
# Store Chunks in ChromaDB
# ----------------------------------------------------------

def create_vector_store(chunks, embeddings):

    client = chromadb.Client()

    # Delete the old collection if it exists
    try:
        client.delete_collection(
            name="current_song"
        )
    except Exception:
        pass

    # Create a fresh collection for the current song
    collection = client.create_collection(
        name="current_song"
    )

    collection.add(
        documents=chunks,
        embeddings=embeddings.tolist(),
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    return collection


# ----------------------------------------------------------
# Function 6
# Retrieve Relevant Chunks
# ----------------------------------------------------------

def retrieve_chunks(
    question,
    collection
):

    # Convert question to embedding

    question_embedding = embedding_model.encode(
        question
    )

    # Search ChromaDB

    results = collection.query(
        query_embeddings=[
            question_embedding.tolist()
        ],
        n_results=3
    )

    return results


# ----------------------------------------------------------
# Function 7
# Generate Answer
# ----------------------------------------------------------

def generate_answer(
    question,
    retrieved_chunks
):

    context = "\n\n".join(
        retrieved_chunks
    )

    prompt = f"""
    Answer the question using ONLY the
    provided song lyrics context.

    Context:
    {context}

    Question:
    {question}
    """

    response = model.generate_content(
        prompt
    )

    return response.text

# ----------------------------------------------------------
# Function 8
# Generate Song Summary
# ----------------------------------------------------------

def generate_summary(lyrics):

    prompt = f"""
    Meaning of the Song: (give heading bold letters ####)
    Explain the overall meaning of this song
    in just 2-3 simple sentences.

    Briefly cover the main theme and emotional message.
    Avoid headings, bullet points and detailed explanations.
    
    Lyrics:

    {lyrics}
    """

    response = model.generate_content(
        prompt
    )

    return response.text



# ----------------------------------------------------------
# Streamlit Page Settings
# ----------------------------------------------------------

st.set_page_config(
    page_title="AI Song Lyrics Assistant",
    page_icon="🎵",
    layout="wide"
)


# ----------------------------------------------------------
# App Title
# ----------------------------------------------------------

st.title("🎵 AI Song Lyrics & Meaning Assistant")

st.write("""
-Please provide a YouTube URL which has captions to get the song lyrics-
""")



# ==========================================================
# YOUTUBE LINK PROCESSING
# ==========================================================

youtube_url = st.text_input(
    "Paste YouTube URL"
)

if youtube_url:

    try:

        # Step 1
        # Extract Video ID

        video_id = get_video_id(
            youtube_url
        )

        if not video_id:

            st.error(
                "Please enter a valid YouTube URL."
            )

            st.stop()

        st.success(
            "Video ID Extracted Successfully"
        )


        # Step 2
        # Fetch Transcript

        try:

            lyrics = get_transcript(
                video_id
            )

            st.success(
                "YouTube transcript fetched successfully."
            )

        except Exception:

            st.error(
                "Transcript not available. Please choose a YouTube video with available captions."
            )

            st.stop()

        # --------------------------------------------------
        # lyrics = one big string containing the song text
        # --------------------------------------------------

        st.subheader(
            "Lyrics"
        )

        st.text(
            lyrics
        )

        summary = generate_summary(
            lyrics
        )


        st.write(summary)


        # --------------------------------------------------
        # Chunking
        # --------------------------------------------------

        chunks = chunk_lyrics(
            lyrics
        )


        # --------------------------------------------------
        # Embeddings
        # --------------------------------------------------

        embeddings = create_embeddings(
            chunks
        )


        # --------------------------------------------------
        # Vector Store
        # --------------------------------------------------

        collection = create_vector_store(
            chunks,
            embeddings
        )


        # --------------------------------------------------
        # Retrieval Testing
        # --------------------------------------------------

        st.subheader("Ask About The Song")

        question = st.text_input(
            "Enter your question"
        )

        if question:

            results = retrieve_chunks(
                question,
                collection
            )


            retrieved_chunks = results["documents"][0]


            # --------------------------------------------------
            # Gemini Answer
            # --------------------------------------------------

            answer = generate_answer(
                question,
                retrieved_chunks
            )

            st.subheader(
                "AI Answer"
            )

            st.write(answer)

    except Exception as e:

        st.error(
            f"Error: {e}"
        )



