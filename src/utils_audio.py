
import torch, torchaudio, os
import soundfile as sf
import numpy as np
import config
mel_transform = torchaudio.transforms.MelSpectrogram(sample_rate=config.SAMPLE_RATE,n_fft=400,hop_length=160,n_mels=config.N_MELS)
def load_audio(path):
    wav, sr = sf.read(path)
    wav = torch.FloatTensor(wav)
    if sr != config.SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, config.SAMPLE_RATE).squeeze(0)
    return wav.mean(0) if wav.dim() > 1 else wav
def extract_segments(wav):
    L=config.SAMPLE_RATE*config.CHUNK_SECONDS
    segs=[]
    for i in range(config.SEGMENTS_PER_FILE):
        s=i*L
        if s+L<=len(wav): segs.append(wav[s:s+L])
    return segs
def wav_to_feature(wav):
    mel=mel_transform(wav.unsqueeze(0)).squeeze(0)
    x=mel.mean(dim=1)
    return (x-x.mean())/(x.std()+1e-6)
