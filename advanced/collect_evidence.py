"""Reproduce the toy training curve used on the talk's result slide."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from tiny_vlm import TinyVLM, build_batch, answer_logits, VOCAB, IGNORE, BOS, QUESTION, LEFT, RIGHT

def main():
    torch.manual_seed(7); torch.set_num_threads(1)
    model=TinyVLM(); opt=torch.optim.AdamW(model.parameters(), lr=0.002)
    history=[]
    for step in range(140):
        images,text,targets,_=build_batch(32)
        logits=model(images,text)
        loss=F.cross_entropy(logits.reshape(-1,len(VOCAB)),targets.reshape(-1),ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step in [0,9,19,39,69,99,139]:
            history.append({'step':step+1,'training_loss':round(loss.item(),6)})
    model.eval()
    with torch.no_grad():
        images,_,_,answers=build_batch(256)
        pred=answer_logits(model,images).argmax(-1)
        accuracy=(pred==answers).float().mean().item()
        intervention=torch.zeros(2,1,8,8)
        intervention[0,:,:,0:4]=1;intervention[1,:,:,4:8]=1
        controlled=answer_logits(model,intervention).argmax(-1).tolist()
    data={'torch_version':torch.__version__,'device':'cpu','seed':7,'batch_size':32,'steps':140,
          'validation':'256 freshly generated in-distribution synthetic samples',
          'answer_accuracy':accuracy,'controlled_prediction':[VOCAB[i] for i in controlled],
          'training_history':history,
          'scope':'This does not test understanding of real images or out-of-distribution generalization.'}
    out=Path(__file__).resolve().parent/'results'/'toy_training.json'
    out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(data,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
