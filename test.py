import re
import os
import streamlit as st

from faster_whisper import WhisperModel
from pydantic import BaseModel
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama



# Streamlit Config
st.set_page_config(
    page_title="AI Sales Call Assistant",
    layout="centered"
)

st.title("AI Sales Call Assistant")
st.write("Upload customer audio to detect intent, sentiment, and sales recommendation.")


# ASR Class (same logic)

@st.cache_resource
def load_asr():
    return WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )

class ASR:
    def __init__(self):
        self.model = load_asr()

    def transcribe(self, audio_path: str) -> str:
        segments, _ = self.model.transcribe(audio_path)
        return " ".join(seg.text for seg in segments)

asr = ASR()


# Text Cleaning

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(uh|um|you know|like)\b", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Pydantic Output
class IntentOutput(BaseModel):
    intent: str
    sentiment: str
    entities: List[str]

parser = PydanticOutputParser(pydantic_object=IntentOutput)


# LLM
llm = ChatOllama(
    model="tinyllama",
    temperature=0
)


# UI: Upload Audio

audio_file = st.file_uploader(
    "Upload customer audio",
    type=["wav", "mp3", "m4a"]
)

if audio_file:
    with open("temp_audio.wav", "wb") as f:
        f.write(audio_file.read())

    st.success("Audio uploaded successfully")


    # Transcription
    
    with st.spinner("Transcribing audio..."):
        raw_text = asr.transcribe("temp_audio.wav")

    st.subheader("Raw Transcript")
    st.write(raw_text)

    cleaned_text = clean_text(raw_text)

    st.subheader("Cleaned Text")
    st.write(cleaned_text)

    
    # Intent Prompt
    
    intent_prompt = ChatPromptTemplate.from_template("""
    You are an intent and sentiment classifier for sales calls.

    Text:
    {text}

    Classify:
    - intent (pricing_objection, interest, complaint, purchase_intent, other)
    - sentiment (positive, neutral, negative)
    - entities (keywords)

    {format_instructions}
    """)

    intent_chain = intent_prompt | llm | parser

    
    # Intent Extraction
    
    with st.spinner("Extracting intent and sentiment..."):
        try:
            intent_result = intent_chain.invoke({
                "text": cleaned_text,
                "format_instructions": parser.get_format_instructions()
            })
        except Exception:
            intent_result = IntentOutput(
                intent="other",
                sentiment="neutral",
                entities=[]
            )

    st.subheader("Detected Intent & Sentiment")
    st.json(intent_result.dict())

    
    # Decision Logic
    
    def decide_action(intent_data: IntentOutput) -> str:
        if intent_data.intent == "pricing_objection":
            if intent_data.sentiment == "negative":
                return "Empathize with concern, then explain ROI before discount"
            return "Explain pricing structure clearly"

        if intent_data.intent == "complaint":
            return "Acknowledge issue and ask clarifying question"

        if intent_data.intent == "purchase_intent":
            return "Move to close and discuss onboarding"

        return "Provide general clarification"

    action = decide_action(intent_result)

    st.subheader("Sales Decision")
    st.success(action)

   
    # Recommendation Prompt
    
    recommendation_prompt = ChatPromptTemplate.from_template("""
    You are a sales coach.

    Based on:
    Intent: {intent}
    Sentiment: {sentiment}
    Entities: {entities}

    Give ONE short recommendation for the sales agent.
    """)

    recommendation_chain = recommendation_prompt | llm

    with st.spinner("Generating recommendation..."):
        recommendation = recommendation_chain.invoke({
            "intent": intent_result.intent,
            "sentiment": intent_result.sentiment,
            "entities": ", ".join(intent_result.entities)
        })

    st.subheader("Sales Recommendation")
    st.write(recommendation.content)

    os.remove("temp_audio.wav")
