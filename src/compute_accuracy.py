
import torch, os
from collections import Counter
from model_true_rfa_dfa import RFA, DFA
from utils_audio import load_audio, extract_segments, wav_to_feature
import config
def evaluate(model):
    correct=total=0
    per={l:[0,0] for l in config.LANGUAGES}
    for i,l in enumerate(config.LANGUAGES):
        for f in os.listdir(os.path.join(config.DATASET_DIR,l)):
            wav=load_audio(os.path.join(config.DATASET_DIR,l,f))
            preds=[]
            for seg in extract_segments(wav):
                y,_=model.forward(wav_to_feature(seg))
                preds.append(int(torch.argmax(y)))
            if preds:
                pred=Counter(preds).most_common(1)[0][0]
                per[l][1]+=1; total+=1
                if pred==i: per[l][0]+=1; correct+=1
    return correct,total,per
rfa,dfa=RFA(),DFA()
rfa.load_state_dict(torch.load("rfa_model.pt"))
dfa.load_state_dict(torch.load("dfa_model.pt"))
print("RFA"); c,t,p=evaluate(rfa); print("Overall",c/t); [print(l,p[l][0]/max(1,p[l][1])) for l in p]
print("\nDFA"); c,t,p=evaluate(dfa); print("Overall",c/t); [print(l,p[l][0]/max(1,p[l][1])) for l in p]
