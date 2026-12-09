"""Score paired renders with local pinned checkpoints. Source renders are evaluator-only."""
import argparse
import json
from pathlib import Path
import re

from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, Qwen2VLForConditionalGeneration

from checked_io import save


MODELS = {
    "siglip": ("google/siglip2-giant-opt-patch16-384","a713301b217d38485fb2204c808367d10bc3cc40"),
    "vqa": ("Qwen/Qwen2-VL-7B-Instruct","eed13092ef92e448dd6875b2a00151bd3f7db0ac"),
    "dino": ("facebook/dinov2-base","f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
}
SIDES = ("front","back")


def checkpoint(metric):
    repo, revision = MODELS[metric]
    path = Path("data/models") / repo.replace("/","--") / revision
    if not path.exists():
        path = Path.home()/".cache/huggingface/hub"/("models--"+repo.replace("/","--"))/"snapshots"/revision
    return path


def views(root, key):
    return [Image.open(root/"views"/key/(side+".png")).convert("RGB") for side in SIDES]


@torch.inference_mode()
def score(root, metric):
    inputs = json.loads((root/"inputs.json").read_text())
    keys = sorted({(r["family"],r["image"],r["caption"]) for r in inputs["rows"] if r["image"]})
    path = checkpoint(metric)
    loader = AutoImageProcessor if metric=="dino" else AutoProcessor
    processor = loader.from_pretrained(path,local_files_only=True,use_fast=False)
    cls = Qwen2VLForConditionalGeneration if metric=="vqa" else AutoModel
    dtype = torch.float32 if metric=="dino" else torch.bfloat16
    options = {"device_map":{"":0}} if metric=="vqa" else {}
    model = cls.from_pretrained(path,local_files_only=True,dtype=dtype,**options).cuda().eval()
    features, scores = {}, {}
    if metric=="dino":
        images = sorted({k for _,k,_ in keys} | {r["image"] for r in inputs["references"].values() if r["image"]})
        for i in range(0,len(images),8):
            batch = images[i:i+8]
            x = processor(images=[v for k in batch for v in views(root,k)],return_tensors="pt").to("cuda")
            out = torch.nn.functional.normalize(model(**x).last_hidden_state[:,0].float(),dim=-1)
            features.update(zip(batch,out.reshape(len(batch),2,-1).cpu(),strict=True))
    for family,key,caption in keys:
        if metric=="dino":
            ref = inputs["references"][family]["image"]
            values = (features[ref]*features[key]).sum(dim=-1).tolist() if ref else None
        elif metric=="siglip":
            x = processor(text=[caption],images=views(root,key),padding="max_length",truncation=True,
                          max_length=64,return_tensors="pt").to("cuda")
            logits = model(input_ids=x.input_ids,pixel_values=x.pixel_values.to(dtype)).logits_per_image
            values = logits.float().sigmoid()[:,0].tolist()
        else:
            question = "Is this LEGO set "+re.sub(r"[.!?]+$",""," ".join(caption.split())).lower()+"?"
            messages = [{"role":"user","content":[{"type":"image"},{"type":"text","text":question}]}]
            prompt = processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            x = processor(text=[prompt,prompt],images=views(root,key),padding=True,return_tensors="pt").to("cuda")
            generated = model.generate(**x,max_new_tokens=1,do_sample=False,output_scores=True,return_dict_in_generate=True)
            yes, = processor.tokenizer.encode("Yes",add_special_tokens=False)
            values = generated.scores[0].float().softmax(dim=-1)[:,yes].tolist()
        scores[family+"/"+key] = values
    save(root/(metric+".json"),dict(model=MODELS[metric],sides=SIDES,scores=scores))
    print(metric,len(keys),"distinct caption/endpoint pairs",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("metric",choices=MODELS)
    args=parser.parse_args()
    score(args.root,args.metric)
