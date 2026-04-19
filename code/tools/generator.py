import os
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
MODEL_SOURCE = os.path.join(PROJECT_ROOT, "models") if os.path.isdir(os.path.join(PROJECT_ROOT, "models")) else MODEL_NAME


@st.cache_resource
def get_chat_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_SOURCE, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_SOURCE, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=True
    )
    model.eval()

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        max_new_tokens=512,
        do_sample=False,
        repetition_penalty=1.1,
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id,
        truncation=True,
    )

    llm = HuggingFacePipeline(pipeline=pipe)
    return ChatHuggingFace(llm=llm)