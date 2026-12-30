import subprocess


# MIC_DEVICE = "plughw:3,0"
AUDIO_FILE = "$HOME/vision-llm/src/audio/input.wav"
WHISPER_PATH = "$HOME/Documents/git/Vision-LLM-20233656/whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "$HOME/Documents/git/Vision-LLM-20233656/whisper.cpp/models/ggml-base.bin"
RECORD_SECONDS = 5


print("말씀을 시작해 주세요.")

# arecord \
#     -D plughw:3,0 \
#     -f S16_LE \
#     -r 16000 \
#     -c 1 \
#     -d 5 \
#     $HOME/vision-llm/src/audio/input.wav
# ```


subprocess.run(
    [
        "pasuspender", "--",
        "arecord",
        "-f", "S16_LE",
        "-r", "16000",
        "-c", "1",
        "-d", str(RECORD_SECONDS),
        AUDIO_FILE,
    ],
    check=True,
)

# $HOME/Documents/git/Vision-LLM-20233656/whisper.cpp/build-cpu/bin/whisper-cli \
#     -m $HOME/Documents/git/Vision-LLM-20233656/whisper.cpp/models/ggml-base.bin \
#     -f $HOME/vision-llm/src/audio/input.wav \
#     -l ko \
#     -nt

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


text = result.stdout.strip()

print("STT 결과:")
print(text)