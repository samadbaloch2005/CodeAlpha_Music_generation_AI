# Task 3: Music Generation with AI 
# Built for CodeAlpha Internship [cite: 3]

import glob
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation

# 1. Function to load MIDI files and get notes [cite: 36, 37]
def get_notes():
    notes = []
    # Loop through all .mid files in your folder
    for file in glob.glob("data/*.mid"):
        midi = converter.parse(file)
        print("Parsing %s" % file)
        
        notes_to_parse = None
        parts = instrument.partitionByInstrument(midi)
        
        if parts: # If file has multiple instrument parts
            notes_to_parse = parts.parts[0].recurse()
        else: # If it is a flat file
            notes_to_parse = midi.flat.notes

        for element in notes_to_parse:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append('.'.join(str(n) for n in element.normalOrder))
    return notes

# 2. Simple Neural Network Architecture (LSTM) 
def create_model(network_input, n_vocab):
    model = Sequential()
    model.add(LSTM(256, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(256))
    model.add(Dense(n_vocab))
    model.add(Activation('softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')
    return model

print("AI Music Model Initialized successfully!")
import streamlit as st
import os

# --- UI/UX Header ---
st.title("AI Music Generator 🎵")
st.write("Upload a MIDI file and let the AI learn the patterns to generate new music!")

# --- Sidebar Info ---
st.sidebar.header("About Task 3")
st.sidebar.info("This AI uses LSTM (Long Short-Term Memory) networks to generate music sequences.")

# --- File Uploader ---
uploaded_file = st.file_uploader("Choose a MIDI file (.mid)", type="mid")

if uploaded_file is not None:
    # Save the uploaded file to a 'data' folder
    if not os.path.exists("data"):
        os.makedirs("data")
    
    with open(os.path.join("data", uploaded_file.name), "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.success(f"File '{uploaded_file.name}' saved! Click below to start the AI Brain.")

    # --- Action Button ---
    if st.button("Start AI Training"):
        st.write("🤖 AI is reading the notes... please wait.")
        # This calls the functions we wrote earlier
        user_notes = get_notes()
        st.write(f"Found {len(user_notes)} notes in your music!")
        st.balloons() # Just for a fun UI effect!