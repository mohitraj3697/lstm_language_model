import streamlit as st
import numpy as np
import pickle
import json
import os
import torch
import torch.nn as nn
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page Configuration
st.set_page_config(
    page_title="Word Predictor | GPU Accelerated",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling (Dark Theme & Aesthetics)
st.markdown("""
<style>
    /* Global Base Styling */
    .main {
        background-color: #0f172a;
        color: #f8fafc;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header Gradient Title */
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.15rem;
        margin-bottom: 1.8rem;
    }
    
    /* Glassmorphic Container Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border-radius: 14px;
        padding: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        margin-bottom: 1.5rem;
    }
    
    /* Highlighted Prediction Output Box */
    .prediction-output-box {
        background: #1e293b;
        border-left: 4px solid #38bdf8;
        padding: 1.25rem;
        border-radius: 8px;
        font-size: 1.25rem;
        line-height: 1.6;
        color: #e2e8f0;
        box-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.2);
    }
    
    .new-word-highlight {
        color: #38bdf8;
        font-weight: 700;
        background-color: rgba(56, 189, 248, 0.15);
        padding: 2px 6px;
        border-radius: 4px;
    }
    
    /* Metric Pill Badges */
    .metric-pill {
        display: inline-block;
        background: #334155;
        color: #cbd5e1;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 8px;
    }

    /* StButton styling override */
    div.stButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #4f46e5 100%);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.4rem;
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 14px 0 rgba(2, 132, 199, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# LSTM Model Definition
class PyTorchLSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=150, num_layers=2):
        super(PyTorchLSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embeds = self.embedding(x)
        lstm_out, _ = self.lstm(embeds)
        last_out = lstm_out[:, -1, :]
        logits = self.fc(last_out)
        return logits

# Load Saved Model and Tokenizer (Cached)
@st.cache_resource
def load_pytorch_model():
    pkl_path = 'model.pkl'
    tokenizer_path = 'tokenizer.pkl'
    config_path = 'config.json'

    if not os.path.exists(pkl_path):
        return None, None, None, None

    with open(pkl_path, 'rb') as f:
        payload = pickle.load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    vocab_size = payload['vocab_size']
    embedding_dim = payload.get('embedding_dim', 100)
    hidden_dim = payload.get('hidden_dim', 150)
    num_layers = payload.get('num_layers', 2)
    max_sequence_len = payload['max_sequence_len']

    model = PyTorchLSTMModel(vocab_size, embedding_dim, hidden_dim, num_layers)
    model.load_state_dict(payload['state_dict'])
    model = model.to(device)
    model.eval()

    tokenizer = None
    if os.path.exists(tokenizer_path):
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)

    return model, payload, tokenizer, device

model, payload, tokenizer, device = load_pytorch_model()

# Prediction Core Helper Functions
def predict_next_words_pt(model, payload, tokenizer, seed_text, n_words, max_len, device):
    current_text = seed_text
    generated_list = []
    
    for _ in range(n_words):
        token_list = tokenizer.texts_to_sequences([current_text])[0]
        if not token_list:
            break
            
        padded_sequence = pad_sequences([token_list], maxlen=max_len-1, padding='pre')
        input_tensor = torch.tensor(padded_sequence, dtype=torch.long).to(device)
        
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            
        pred_idx = np.argmax(probs)
        pred_word = payload['index_word'].get(pred_idx, "")
        
        if not pred_word:
            break
            
        current_text += " " + pred_word
        generated_list.append(pred_word)
        
    return current_text, generated_list

def get_top_k_words_pt(model, payload, tokenizer, seed_text, max_len, device, k=5):
    token_list = tokenizer.texts_to_sequences([seed_text])[0]
    if not token_list:
        return []
        
    padded_sequence = pad_sequences([token_list], maxlen=max_len-1, padding='pre')
    input_tensor = torch.tensor(padded_sequence, dtype=torch.long).to(device)
    
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        
    top_indices = np.argsort(probs)[-k:][::-1]
    
    results = []
    for idx in top_indices:
        word = payload['index_word'].get(idx, "")
        prob = probs[idx]
        if word:
            results.append((word, float(prob)))
            
    return results

# Sidebar Setup
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    
    num_words = st.slider(
        "Number of words to generate:",
        min_value=1,
        max_value=20,
        value=5,
        step=1
    )
    
    st.markdown("---")
    st.markdown("### ⚡ Model & Hardware Info")
    if model and payload:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        st.markdown(f"- **Hardware Acceleration**: `{gpu_name}`")
        st.markdown(f"- **Saved Model File**: `model.pkl` (Pickle)")
        st.markdown(f"- **Vocabulary Size**: `{payload['vocab_size']}` words")
        st.markdown(f"- **Max Seq Length**: `{payload['max_sequence_len']}` tokens")
        st.markdown(f"- **Architecture**: `2-Layer LSTM (150 units)`")
    else:
        st.warning("Model file model.pkl not found. Please run train_gpu.py.")

# Main Page Content
st.markdown('<div class="hero-title">⚡ Word Predictor</div>', unsafe_allow_html=True)

if model is None or payload is None or tokenizer is None:
    st.error("⚠️ Model file `model.pkl` or `tokenizer.pkl` not found.")
    st.info("Please run `python train_gpu.py` in your terminal to train and save `model.pkl`.")
    st.stop()

# User Input Text Area
user_input = st.text_input(
    "Enter a prompt / sentence start:",
    value="The sun was",
    key="seed_input_field",
    placeholder="Type something like 'The sun was'..."
)

col1, col2 = st.columns([1, 4])
with col1:
    predict_btn = st.button("✨ Predict Next Words", use_container_width=True)

if user_input:
    # 1. Top-K Candidate Next Words
    top_k_candidates = get_top_k_words_pt(model, payload, tokenizer, user_input, payload['max_sequence_len'], device, k=5)
    
    if top_k_candidates:
        st.markdown("#### 🎯 Top 5 Probability Candidates for Next Word:")
        pills_cols = st.columns(len(top_k_candidates))
        for idx, (word, prob) in enumerate(top_k_candidates):
            with pills_cols[idx]:
                st.metric(
                    label=f"Rank #{idx+1}: '{word}'",
                    value=f"{prob*100:.1f}%"
                )

    # 2. Sequential Text Generation
    if predict_btn or user_input:
        st.markdown("---")
        st.markdown("### 📝 Generated Sequence")
        
        with st.spinner("Predicting next words..."):
            full_text, generated_list = predict_next_words_pt(
                model, payload, tokenizer, user_input.strip(), num_words, payload['max_sequence_len'], device
            )
            
        highlighted_gen = " ".join([f'<span class="new-word-highlight">{w}</span>' for w in generated_list])
        output_html = f'{user_input.strip()} {highlighted_gen}'
        
        st.markdown(f'<div class="prediction-output-box">{output_html}</div>', unsafe_allow_html=True)
        
        st.markdown(
            f'<span class="metric-pill">Prompt length: {len(user_input.split())} words</span>'
            f'<span class="metric-pill">Generated: {len(generated_list)} words</span>'
            f'<span class="metric-pill">Total length: {len(full_text.split())} words</span>',
            unsafe_allow_html=True
        )

