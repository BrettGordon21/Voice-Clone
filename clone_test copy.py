nfrom TTS.api import TTS

# Load the XTTS model
tts = TTS(model_name="xtts_v2")

# Text you want to synthesize
text = "This is Steve's cloned voice speaking through Coqui XTTS."

# Full or relative path to your voice clip
reference_clip = "steve_clean.wav"  # Make sure this file is in the same folder

# Output WAV file
output_file = "steve_clone_output.wav"

# Language of the speech
language = "en"

# Run TTS
tts.tts_to_file(
    text=text,
    file_path=output_file,
    speaker_wav=reference_clip,
    language=language
)

print(f"✅ Done! Voice clone saved as: {output_file}")
