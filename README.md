# Music Seperator

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CounterFlower/Music-Seperator/blob/main/colab.ipynb)

GPU-accelerated 7-stem audio splitter powered by `demucs-infer` (`htdemucs_6s`) and `mel_band_roformer_karaoke`. Extracts **Lead Vocals, Backup Vocals, Drums, Bass, Guitar, Piano, and Other/Synths**.

## Run in the Cloud (Free GPU)
Click the **Open in Colab** badge above, click the **Play** button on the code cell, and open the generated `https://xxxx.gradio.live` link.

## Local Setup (Windows NVIDIA CUDA)
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python app.py
```
