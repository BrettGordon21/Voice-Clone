import os
import re
import torch
from TTS.api import TTS
from pydub import AudioSegment
import shutil

# === 1. Configuration ===
reference_clip = "steve_clean.wav"  # Ensure it's a clean mono WAV (3–10s long)
language = "en"
output_file = "Sea_of_Gems.wav"

# === 2. Narration Text ===
text = """It could have been easy, I remembered thinking as I
climbed aboard the rickety sailboat that November morning. The
crunch of ice was audible as my weight heeled the boat, caught
in the grip of thin sheet ice that had formed on the river
overnight.
Could have been easy, in that I could have remained in
Fulton. My parents had a cabin next to their house that they let
me live in. It was a pleasant setting on the banks of the Erie
Canal. My mother was the mayor of the town. Though
incorruptible, she could have found me some job like Dog
Catcher if I had asked her, but that was not for me. After my
wife, Sophie, left to go to the city, there was nothing to keep me
there. Winter was closing in, and my plan was to sail south and
leave it all behind.
Time was of the essence, though. I was in fresh water,
and that meant that unless I made it to the sea, my boat would be
frozen in place and probably destroyed. I had gotten a good deal
on the boat for just that reason. Now it was my “hot potato.”"""

# === 3. Clean and Split Text into Sentences ===
def preprocess_text(text):
    text = text.replace('\n', ' ')
    raw_sentences = re.split(r'(?<=[.?!])\s+', text.strip())
    return [s.strip() for s in raw_sentences if len(s.strip().split()) > 3]

sentences = preprocess_text(text)

# === 4. Load XTTS Model (GPU-aware) ===
use_gpu = torch.cuda.is_available()
print(f"🔍 Loading model on {'GPU' if use_gpu else 'CPU'}...")
tts = TTS(model_name="xtts_v2", progress_bar=True, gpu=use_gpu)

# === 5. Generate Chunks ===
os.makedirs("chunks", exist_ok=True)

print("🔊 Generating audio chunks...")
for idx, sentence in enumerate(sentences):
    chunk_path = f"chunks/chunk_{idx:03}.wav"
    print(f"   🔹 Synthesizing chunk {idx + 1}/{len(sentences)}...")
    tts.tts_to_file(
        text=sentence,
        file_path=chunk_path,
        speaker_wav=reference_clip,
        language=language,
        split_sentences=False
    )
print("✅ Audio chunks complete.")

# === 6. Combine Chunks into Final Audio ===
print("🎧 Combining audio into final file...")
final_audio = AudioSegment.empty()
for idx in range(len(sentences)):
    chunk = AudioSegment.from_wav(f"chunks/chunk_{idx:03}.wav")
    final_audio += chunk
final_audio.export(output_file, format="wav")

print(f"✅ Done! Voice clone saved as: {output_file}")

# === 7. Optional: Clean up temporary chunks ===
shutil.rmtree("chunks")
print("🧹 Temporary chunks cleaned up.")
