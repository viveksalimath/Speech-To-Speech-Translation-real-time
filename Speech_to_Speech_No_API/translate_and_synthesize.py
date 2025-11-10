import time

import numpy as np
import soundfile as sf
import torch
from transformers import (AutoModelForSpeechSeq2Seq, AutoProcessor, BarkModel,
                          AutoProcessor)
from utils import audio_queue, calculate_rms, play_audio

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load Whisper model and processor
processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")
model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-large-v3")
model.to(device)

# Load Bark model and processor
bark_model = BarkModel.from_pretrained("suno/bark").to(device)
bark_model.to(device)

def translate_and_synthesize(stop_event):
    while not stop_event.is_set():
        audio_data = audio_queue.get()
        if audio_data.size == 0:
            continue

        rms_energy = calculate_rms(audio_data)
        if rms_energy < 10:
            continue
        
        # Convert int16 NumPy array to float32, as expected by the Whisper processor
        waveform = audio_data.astype(np.float32) / 32768.0

        inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to(device)
        with torch.no_grad():
            predicted_ids = model.generate(input_features)
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        print("Translated Text:", transcription)

        # Bark does not require a separate processor for simple text-to-speech
        inputs = processor(text=[transcription], return_tensors="pt")
        speech_values = bark_model.generate(**inputs.to(device), do_sample=True)
        
        audio_array = speech_values.cpu().numpy().squeeze()
        play_audio(audio_array, bark_model.generation_config.sample_rate)
