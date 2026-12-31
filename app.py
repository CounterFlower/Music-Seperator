import os
import sys
import shutil
import torch
import gradio as gr
import static_ffmpeg
from demucs_infer.separate import main as demucs_main
from audio_separator.separator import Separator

static_ffmpeg.add_paths()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4 if DEVICE == "cuda" else 1
IN_COLAB = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ

APP_DIR = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
BASE_OUT = os.path.join(APP_DIR, "separated_output")
MODEL_DIR = os.path.join(APP_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

vocal_sep = Separator(
    output_dir=BASE_OUT,
    model_file_dir=MODEL_DIR,
    output_format="WAV",
    mdxc_params={"overlap": 2, "batch_size": BATCH_SIZE}
)
vocal_sep.load_model(model_filename="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt")

def separate_audio(audio_path):
    if not audio_path:
        return [None] * 7

    os.makedirs(BASE_OUT, exist_ok=True)
    track_name = os.path.splitext(os.path.basename(audio_path))[0]
    stem_folder = os.path.join(BASE_OUT, "htdemucs_6s", track_name)

    demucs_main([
        "-n", "htdemucs_6s",
        "-d", DEVICE,
        "--segment", "7",
        "-o", BASE_OUT,
        audio_path
    ])

    vocals_wav = os.path.join(stem_folder, "vocals.wav")
    lead_out = os.path.join(stem_folder, "lead_vocals.wav")
    backup_out = os.path.join(stem_folder, "backup_vocals.wav")

    sep_files = vocal_sep.separate(vocals_wav)
    for f in sep_files:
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
    title=f"AI Stem Splitter ({DEVICE.upper()})",
    description="Extract Lead Vocals, Backup Vocals, Drums, Bass, Guitar, Piano, and Synths."
)

if __name__ == "__main__":
    if IN_COLAB:
        ui.launch(share=True, debug=True)
    else:
        import webview
        _, local_url, _ = ui.launch(prevent_thread_lock=True, quiet=True)
        window = webview.create_window("AI Stem Splitter", local_url, width=1100, height=820)
        webview.start()
        os._exit(0)
