import queue
import time

import numpy as np
import pygame

audio_queue = queue.Queue()

def is_speech(audio_data, threshold=2000):
    return np.max(np.abs(audio_data)) > threshold

def calculate_rms(audio_data):
    return np.sqrt(np.mean(np.square(audio_data), axis=-1))

def play_audio(audio_array, sample_rate):
    # Ensure the array is in the correct format for pygame (int16)
    sound_data = (audio_array * 32767).astype(np.int16)
    sound = pygame.sndarray.make_sound(sound_data)
    sound.play()
    while pygame.mixer.get_busy():
        time.sleep(0.1)

# Initialize Pygame for audio playback
pygame.init()
pygame.mixer.init()
