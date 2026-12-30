import os
import shutil
import subprocess
import torch
import gradio as gr
import static_ffmpeg
from audio_separator.separator import Separator

static_ffmpeg.add_paths()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_OUT = os.path.abspath("separated_output")

vocal_sep = Separator(
    output_dir=BASE_OUT,
    output_format="WAV",
    mdxc_params={"overlap": 2, "batch_size": 4}
)
vocal_sep.load_model(model_filename="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt")

def separate_audio(audio_path):
    if not audio_path:
        return [None] * 7

    os.makedirs(BASE_OUT, exist_ok=True)
    track_name = os.path.splitext(os.path.basename(audio_path))[0]
    stem_folder = os.path.join(BASE_OUT, "htdemucs_6s", track_name)

    # 1. Extract the 6 base stems (~9 seconds on RTX 4050)
    subprocess.run([
        "demucs-infer",
        "-n", "htdemucs_6s",
        "-d", DEVICE,
        "--segment", "7",
        "-o", BASE_OUT,
        audio_path
    ], check=True)

    vocals_wav = os.path.join(stem_folder, "vocals.wav")
    lead_out = os.path.join(stem_folder, "lead_vocals.wav")
    backup_out = os.path.join(stem_folder, "backup_vocals.wav")

    # 2. Split vocals.wav into Lead Vocals vs. Backup Vocals and move them into stem_folder
    sep_files = vocal_sep.separate(vocals_wav)
    for f in sep_files:
        # Check both BASE_OUT and current working directory
        candidates = [
            f,
            os.path.join(BASE_OUT, os.path.basename(f)),
            os.path.abspath(os.path.basename(f)),
        ]
        src_path = next((p for p in candidates if os.path.exists(p)), None)
        if not src_path:
            continue

        if "(Vocals)" in os.path.basename(src_path):
            shutil.move(src_path, lead_out)
        elif "(Instrumental)" in os.path.basename(src_path):
            shutil.move(src_path, backup_out)

    if not os.path.exists(lead_out):
        lead_out = vocals_wav
    if not os.path.exists(backup_out):
        backup_out = None

    return [
        lead_out,
        backup_out,
        os.path.join(stem_folder, "drums.wav"),
        os.path.join(stem_folder, "bass.wav"),
        os.path.join(stem_folder, "guitar.wav"),
        os.path.join(stem_folder, "piano.wav"),
        os.path.join(stem_folder, "other.wav"),
    ]

ui = gr.Interface(
    fn=separate_audio,
    inputs=gr.Audio(type="filepath", label="Upload Music File (MP3, WAV, FLAC)"),
    outputs=[
        gr.Audio(label="Lead Vocals"),
        gr.Audio(label="Backup Vocals"),
        gr.Audio(label="Drums"),
        gr.Audio(label="Bass"),
        gr.Audio(label="Guitar"),
        gr.Audio(label="Piano"),
        gr.Audio(label="Other / Synths"),
    ],
    title=f"AI Stem Splitter (Running on {DEVICE.upper()})",
    description="Upload a song to extract Lead Vocals, Backup Vocals, Drums, Bass, Guitar, Piano, and Synths."
)

if __name__ == "__main__":
    ui.launch()
