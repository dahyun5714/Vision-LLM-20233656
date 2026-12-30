import subprocess


MIC_DEVICE = "plughw:0,0"
AUDIO_FILE = "$HOME/Documents/git/Vision-LLM-20233656/src/audio/input.wav"
WHISPER_PATH = "$HOME/Documents/git/Vision-LLM-20233656/whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "$HOME/Documents/git/Vision-LLM-20233656/whisper.cpp/models/ggml-base.bin"
RECORD_SECONDS = 5
PIPER_PYTHON = "$HOME/Documents/git/Vision-LLM-20233656/.piper_venv/bin/python"
PIPER_MODEL = "$HOME/Documents/git/Vision-LLM-20233656/src/models/Piper/ko_KR-kss-medium.onnx"
OUTPUT_FILE = "$HOME/Documents/git/Vision-LLM-20233656/src/audio/response.wav"


def speech_to_text():
    subprocess.run(
        [
            "pasuspender", "--",
            "arecord",
            "-D", MIC_DEVICE,
            "-f", "S16_LE",
            "-r", "16000",
            "-c", "1",
            "-d", str(RECORD_SECONDS),
            AUDIO_FILE,
        ],
        check=True,
    )

    result = subprocess.run(
        [
            WHISPER_PATH,
            "-m", WHISPER_MODEL,
            "-f", AUDIO_FILE,
            "-l", "ko",
            "--no-timestamps",
        ],
        text=True,
        capture_output=True,
        check=True,
    )


    return result.stdout.strip()

def text_to_speech(text):
    subprocess.run(
        [
            PIPER_PYTHON,
            "-m",
            "piper",

            "-m",
            PIPER_MODEL,

            "-f",
            OUTPUT_FILE,

            "--",
            text,
        ],
        check=True,
    )

    subprocess.run(
        [
            "aplay",
            OUTPUT_FILE,
        ],
        check=True,
    )

question = speech_to_text()
print(question)
text_to_speech(question)