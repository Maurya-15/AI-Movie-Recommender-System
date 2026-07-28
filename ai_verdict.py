import streamlit as st
import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Gemini
api_key = os.getenv("GOOGLE_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

generation_config = {
  "temperature": 0.4,
  "top_p": 0.95,
  "top_k": 40,
  "max_output_tokens": 800,
}

system_instruction = """You are an AI Movie Analyst for Cinematcher AI.
Compare these two movies objectively and in profound detail.
Write extremely detailed, multi-paragraph comparisons suitable for deeply invested movie enthusiasts.
Do NOT invent facts. ONLY use the supplied metadata.
Return the response in markdown.
Your response MUST be highly detailed, providing at least 1-2 full paragraphs for the overall comparison.
Be factual, thorough, analytical, and highly descriptive.

Format your response EXACTLY with these sections:
### Overall Comparison
[Provide 1-2 detailed paragraphs analyzing the thematic, directorial, and storytelling similarities and differences here.]

### Strengths of [Movie A]
- [Detailed bullet 1]
- [Detailed bullet 2]
- [Detailed bullet 3]

### Strengths of [Movie B]
- [Detailed bullet 1]
- [Detailed bullet 2]
- [Detailed bullet 3]

### Who Should Watch [Movie A]?
[Detailed paragraph explaining target audience demographic and psychological appeal.]

### Who Should Watch [Movie B]?
[Detailed paragraph explaining target audience demographic and psychological appeal.]
"""

@st.cache_data(ttl=86400, show_spinner=False)
def generate_ai_verdict(movie1_data: dict, movie2_data: dict, rev: int = 2) -> str:
    """
    Generate an AI Verdict comparing two movies using Gemini.
    Cached based on the unique combination of the two movie data dictionaries.
    """
    if not api_key:
        raise ValueError("Missing GOOGLE_API_KEY")
        
    # Inject system instruction inside function to ensure cache busts if it changes
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=system_instruction
    )
    
    prompt = f"""
Here is the raw metadata for the two movies you need to compare.

### Movie A
Title: {movie1_data.get('title')}
Genres: {', '.join(movie1_data.get('genres', []))}
Overview: {movie1_data.get('overview')}
Director: {movie1_data.get('director')}
Top Cast: {', '.join(movie1_data.get('cast', []))}
Runtime: {movie1_data.get('runtime')} mins
Rating: {movie1_data.get('rating')}
Language: {movie1_data.get('language')}
Release Date: {movie1_data.get('release_date')}
Popularity: {movie1_data.get('popularity')}

### Movie B
Title: {movie2_data.get('title')}
Genres: {', '.join(movie2_data.get('genres', []))}
Overview: {movie2_data.get('overview')}
Director: {movie2_data.get('director')}
Top Cast: {', '.join(movie2_data.get('cast', []))}
Runtime: {movie2_data.get('runtime')} mins
Rating: {movie2_data.get('rating')}
Language: {movie2_data.get('language')}
Release Date: {movie2_data.get('release_date')}
Popularity: {movie2_data.get('popularity')}
"""
    response = model.generate_content(prompt)
    return response.text
