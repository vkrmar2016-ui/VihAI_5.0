# VihAI 4.0 — Multi-Model Edition

## What changed
- Groq and NVIDIA model catalogues are queried when the app starts.
- Select multiple available chat models in **Models working together**.
- Every selected model receives the same request concurrently.
- A selected coordinator compares successful answers and writes one combined response.
- Individual model answers and model errors are available in an expander after AI Chat responses.
- The SQLite history is displayed oldest-to-newest so recent conversation context is sent in the right order.
- Added a welcome screen: enter the username `alpha` and press **Open VihAI** to access the app features. This is only a simple UI gate, not secure authentication.
- Image Studio now offers NVIDIA FLUX.2-klein-4B and FLUX.1-dev through NVIDIA hosted image-generation endpoints, plus the existing Pollinations option. NVIDIA image generation requires a valid NVIDIA API key and account access to the selected endpoint.
- Existing VihAI tools (translation, web search, video/GIF studio, 3D studio, TTS, STT, music, maths, coding, analytics and document analysis) are retained.

## Setup
1. Install packages: `python -m pip install -r requirements.txt`
2. Add API keys as Streamlit secrets or environment variables. Never commit real keys.
3. Run: `python -m streamlit run "VihAI maximum.py"`

Example `.streamlit/secrets.toml` (create locally; do not upload it):

```toml
GROQ_API_KEY = "your-groq-key"
NVIDIA_API_KEY = "your-nvidia-key"
TRIPO_API_KEY = "your-tripo-key"
POLLINATIONS_API_KEY = "your-pollinations-key"
# No separate image key is needed: NVIDIA image generation uses NVIDIA_API_KEY.
```

## Multi-model cost and availability
- All models selected in the sidebar are called for each request. This can use many API calls, take longer, and incur provider charges or rate limits.
- The final coordinator makes an additional synthesis call when more than one model succeeds.
- Only chat models available to the connected API account are expected to work. The app skips models that fail; it cannot make unavailable or incompatible models work.
- If the model catalogue endpoint is unavailable, a small fallback list of commonly used Groq IDs is shown; provider validation still applies.

## Memory and deployment
- `nova_memory.db` is local SQLite storage. Keep a private backup; do not commit it to a public GitHub repository because it may contain chat history and saved notes.
- Streamlit-hosted filesystems may be reset or replaced during redeploys. For dependable cloud-persistent memory, use a persistent database service rather than relying on a local SQLite file.

## Existing feature limitations
- STT uses Groq Whisper and therefore requires a working Groq key.
- TTS uses gTTS and needs internet access.
- Video Studio creates storyboards and GIFs; it is not generative text-to-video.
- Local 3D mode creates primitive geometry. Tripo cloud mode may require paid credits.
- Music Studio creates simple synthesized note sequences, not generative AI music.
