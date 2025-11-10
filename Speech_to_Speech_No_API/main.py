import signal
from threading import Event, Thread

from audio_capture import audio_capture
from translate_and_synthesize import translate_and_synthesize

stop_event = Event()

def signal_handler(sig, frame):
    print("\nStopping threads...")
    stop_event.set()

def main():
    signal.signal(signal.SIGINT, signal_handler)

    audio_thread = Thread(target=audio_capture, args=(stop_event,))
    translate_thread = Thread(target=translate_and_synthesize, args=(stop_event,))

    audio_thread.start()
    translate_thread.start()

    audio_thread.join()
    translate_thread.join()
    print("Threads stopped.")
if __name__ == "__main__":
    main()
