import os
import sys
import time
import pyttsx3
import speech_recognition as sr
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# ---------- Environment tweaks ----------
# Silence HF tokenizers parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Optional: on Apple Silicon, allow CPU fallback if MPS is flaky
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# ---------- Config ----------
WAKE_EXIT_WORDS = {"exit", "quit", "goodbye", "stop", "shutdown", "bye"}
LISTEN_TIMEOUT = 3            # seconds to wait for speech to start
PHRASE_TIME_LIMIT = 6         # seconds max per utterance
ENERGY_THRESHOLD = None       # set a number to fix threshold, or None to auto-calibrate
USE_INPUT_DEVICE_INDEX = False
INPUT_DEVICE_INDEX = 0        # set after listing devices (see helper below)

# Generation settings (kept light for speed)
MODEL_NAME = "gpt2"
MAX_NEW_TOKENS = 120
NO_REPEAT_NGRAM_SIZE = 2
TEMPERATURE = 0.7             # 0.7 ~ balanced; lower = safer/more predictable

# ---------- Init TTS ----------
tts = pyttsx3.init()

def say(text: str):
    print(f"AI says: {text}")
    try:
        tts.say(text)
        tts.runAndWait()
    except Exception as e:
        print(f"[TTS warning] {e}")

# ---------- Init SR ----------
rec = sr.Recognizer()

def choose_device_if_needed():
    """Print devices and optionally return an index, to help you pick a mic."""
    import pyaudio
    p = pyaudio.PyAudio()
    print("\nAvailable audio input devices:")
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if int(info.get("maxInputChannels", 0)) > 0:
            print(f"  [{i}] {info.get('name')} — {info.get('hostApi', 'api')} ch={info.get('maxInputChannels')}")
    p.terminate()
    print("Set USE_INPUT_DEVICE_INDEX=True and INPUT_DEVICE_INDEX=<number> at top if needed.\n")

# ---------- Init model ----------
def init_model():
    print("Loading language model…")
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

    # Pick device automatically
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model.to(device)
    model.eval()
    print(f"Model loaded on {device}")
    return tokenizer, model, device

tokenizer, model, device = init_model()

def generate_reply(prompt: str) -> str:
    # Fix warnings by using truncation+max_length here and ONLY max_new_tokens in generate
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    input_ids = enc["input_ids"].to(device)
    attn = enc.get("attention_mask", None)
    if attn is not None:
        attn = attn.to(device)

    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            max_new_tokens=MAX_NEW_TOKENS,
            no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            do_sample=True,
            temperature=TEMPERATURE,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    # Return only continuation (optional: simple post-process)
    if len(text) > len(prompt):
        return text[len(prompt):].strip()
    return text.strip()

def listen_once() -> str | None:
    """Listen for one short utterance. Returns recognized text or None."""
    kwargs = {}
    if USE_INPUT_DEVICE_INDEX:
        kwargs["device_index"] = INPUT_DEVICE_INDEX

    try:
        with sr.Microphone(**kwargs) as source:
            if ENERGY_THRESHOLD is None:
                rec.adjust_for_ambient_noise(source, duration=0.6)
            else:
                rec.energy_threshold = ENERGY_THRESHOLD

            print("Listening… (say 'exit' to stop)")
            audio = rec.listen(
                source,
                timeout=LISTEN_TIMEOUT,          # how long to wait for speech to start
                phrase_time_limit=PHRASE_TIME_LIMIT  # cap length of utterance
            )
    except sr.WaitTimeoutError:
        # No speech started in time window—just return None to continue the loop
        return None
    except Exception as e:
        print(f"[Mic warning] {e}")
        return None

    try:
        print("Recognizing…")
        text = rec.recognize_google(audio)
        return text.strip()
    except sr.UnknownValueError:
        print("Sorry, I couldn’t understand.")
        return None
    except sr.RequestError as e:
        print(f"[SR service error] {e}")
        return None

def main():
    # Helpful once: show devices so user can pick a mic if needed
    if USE_INPUT_DEVICE_INDEX:
        print(f"Using input device index: {INPUT_DEVICE_INDEX}")
    else:
        print("(Tip) If the wrong mic is used, set USE_INPUT_DEVICE_INDEX=True and run choose_device_if_needed().")

    # Uncomment once to list mic devices:
    # choose_device_if_needed()

    say("Voice assistant ready.")

    try:
        while True:
            user = listen_once()
            if not user:
                continue

            print(f"You said: {user}")

            # Exit words
            lowered = user.lower()
            if any(word in lowered.split() for word in WAKE_EXIT_WORDS):
                say("Okay, ending the session. Bye!")
                break

            # Generate & speak
            reply = generate_reply(user)
            # Keep replies compact
            reply = reply.split("\n")[0].strip()
            say(reply)

    except KeyboardInterrupt:
        print("\nStopped by user (Ctrl+C).")
    finally:
        # Make sure TTS engine is shut down cleanly
        try:
            tts.stop()
        except Exception:
            pass

if __name__ == "__main__":
    main()
