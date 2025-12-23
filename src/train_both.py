
import random, os, torch
from model_true_rfa_dfa import RFA, DFA
from utils_audio import load_audio, wav_to_feature
import config
rfa,dfa=RFA(),DFA()
for step in range(config.TRAIN_STEPS):
    idx=random.randint(0,config.NUM_CLASSES-1)
    lang=config.LANGUAGES[idx]
    f=random.choice(os.listdir(os.path.join(config.DATASET_DIR,lang)))
    wav=load_audio(os.path.join(config.DATASET_DIR,lang,f))
    x=wav_to_feature(wav[:config.SAMPLE_RATE*config.CHUNK_SECONDS])
    rfa.train_step(x,idx); dfa.train_step(x,idx)
    if step%config.PRINT_EVERY==0: print("Step",step)
torch.save(rfa.state_dict(),"rfa_model.pt")
torch.save(dfa.state_dict(),"dfa_model.pt")
