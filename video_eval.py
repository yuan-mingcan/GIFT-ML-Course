"""Single-card, no-subtitles Video-MME evaluation with per-question resume."""
import argparse
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
from selector import select

METHODS = ("uniform", "gift", "numpy", "time")
DATASET = "lmms-eval/Video-MME"


def download(repo, folder, *filters):
    folder.mkdir(parents=True, exist_ok=True)
    tool = "aria2c" if shutil.which("aria2c") else "wget"
    command = ["bash", os.environ["GIFT_HFD"], repo, *filters,
               "--local-dir", str(folder.resolve()), "--tool", tool, "-x", "8", "-j", "2"]
    print("hfd", repo, *filters, tool, flush=True)
    env = dict(os.environ)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(key, None)
    for attempt in range(3):
        limited = False
        with subprocess.Popen(command, env=env, cwd=folder.parent, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                if "http status code: 429" in line.lower() or "rate limit you" in line.lower():
                    limited = True
        if proc.returncode == 0:
            return
        if not limited or attempt == 2:
            raise subprocess.CalledProcessError(proc.returncode, command)
        delay = (60, 300)[attempt]
        print(f"HTTP 429: waiting {delay}s before retrying", flush=True)
        time.sleep(delay)


def ready(path):
    return path.is_file() and path.stat().st_size > 0 and not Path(str(path)+".aria2").exists()


def model_source(root, repo):
    if not os.getenv("GIFT_HFD"):
        return repo
    folder = root/"models"/repo.split("/")[-1]
    marker = folder/".complete"
    if not marker.exists() or not ready(folder/"config.json") or not list(folder.glob("*.safetensors")):
        download(repo, folder, "--include", "*.json", "*.safetensors", "*.txt",
                 "*.model", "*.jinja", "*.vocab")
        weights = list(folder.glob("*.safetensors"))
        index = folder/"model.safetensors.index.json"
        if index.exists():
            weights = [folder/f for f in set(json.loads(index.read_text())["weight_map"].values())]
        if not weights or not all(ready(p) for p in [*weights,folder/"config.json",folder/"preprocessor_config.json"]):
            raise RuntimeError(f"Incomplete model in {folder}")
        marker.touch()
    return str(folder)


def fetch(root, name):
    if os.getenv("GIFT_HFD"):
        folder = root/"dataset"
        path = folder/name
        if not ready(path):
            download(DATASET, folder, "--dataset", "--include", name)
        if not ready(path):
            raise RuntimeError(f"Incomplete dataset file: {path}")
        return path
    from huggingface_hub import hf_hub_download
    print("Preparing", name)
    return hf_hub_download(DATASET, name, repo_type="dataset", local_dir=root/"dataset")


def samples(root, full):
    import pyarrow.parquet as pq
    rows = pq.read_table(fetch(root, "videomme/test-00000-of-00001.parquet")).to_pylist()
    by_video = {}
    for r in rows:
        by_video.setdefault(r["videoID"], []).append(r)
    seen = set()
    folder = root/"videos"
    folder.mkdir(exist_ok=True)
    for part in range(1, 21):
        with zipfile.ZipFile(fetch(root, f"videos_chunked_{part:02}.zip")) as archive:
            for member in sorted(archive.namelist()):
                vid = Path(member).stem
                if vid not in by_video or vid in seen or not member.lower().endswith((".mp4",".mkv",".webm")):
                    continue
                target = folder/Path(member).name
                if not target.exists() or target.stat().st_size != archive.getinfo(member).file_size:
                    with archive.open(member) as src, target.with_suffix(".partial").open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    target.with_suffix(".partial").replace(target)
                seen.add(vid)
                yield target, sorted(by_video[vid], key=lambda x:x["question_id"])
                if not full and len(seen) == 2:
                    return
        if not seen:
            raise RuntimeError("No video IDs matched the first archive")
    if len(seen) != len(by_video):
        raise RuntimeError(f"Only matched {len(seen)}/{len(by_video)} videos")


def decode(path):
    import av
    from fractions import Fraction
    from PIL import Image
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        duration = float(s.duration*s.time_base) if s.duration else (c.duration or 0)/av.time_base
        if duration <= 0:
            raise ValueError(f"Missing duration: {path}")
        start = s.start_time or 0
        times = np.linspace(0, max(0,duration-1/float(s.average_rate or Fraction(25))), 128)
        frames = []
        for t in times:
            pos = start + int(t/s.time_base)
            c.seek(pos, stream=s, backward=True)
            last = None
            for frame in c.decode(s):
                last = frame
                if frame.pts is not None and frame.pts >= pos:
                    break
            if last is None:
                raise RuntimeError(f"Seek failed: {path} at {t}")
            image = last.to_image()
            image.thumbnail((896,896),Image.Resampling.LANCZOS)
            frames.append(image)
    return frames


def answer(proc, model, frames, prompt):
    messages = [{"role":"user","content":[{"type":"video"},{"type":"text","text":prompt}]}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], videos=[np.stack([np.asarray(x) for x in frames])],
                  return_tensors="pt").to("cuda")
    out = model.generate(**inputs,do_sample=False,max_new_tokens=12)
    result = proc.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
    hit = re.match(r"^\s*(?:[Tt]he (?:best )?answer is[: ]*)?[(\[]?([A-D])\b", result)
    return hit[1] if hit else "?", result


def main():
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from siglip import SigLipScorer
    from irreplaceability import select_keyframes
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--k", type=int, choices=[4,8,16,32],default=8)
    args = parser.parse_args()
    k = args.k
    root = Path(os.environ["GIFT_ROOT"])
    run = root/("full" if args.full else "pilot")/str(k)
    run.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(root).free < 30*1024**3 and not (run/"summary.json").exists():
        raise RuntimeError("Less than 30 GiB available")
    stream = samples(root,args.full)
    first = next(stream)
    import itertools
    torch.manual_seed(42)
    name = "Qwen/Qwen2.5-VL-7B-Instruct"
    model = None
    records = []
    for path, rows in itertools.chain([first],stream):
        frames = None
        for row in rows:
            qid = row["question_id"]
            dest = run/(qid+".json")
            if dest.exists():
                saved = json.loads(dest.read_text())
                if (saved["qid"], saved["video"], saved["truth"]) != (qid,row["videoID"],row["answer"]) or set(saved["pred"]) != set(METHODS):
                    raise RuntimeError(f"Invalid checkpoint {dest}")
                records.append(saved)
                continue
            if model is None:
                print("Loading SigLIP and", name)
                siglip = model_source(root, "google/siglip-so400m-patch14-384")
                local_name = model_source(root, name)
                scorer = SigLipScorer(device="cuda:0",model_path=siglip)
                proc = AutoProcessor.from_pretrained(local_name,max_pixels=896*896)
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    local_name,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
            if frames is None:
                print("Decoding", path.name)
                frames = decode(path)
            prompt = ("Select the best answer to the following multiple-choice question based on the video. "
                      "Respond with only the letter (A, B, C, or D) of the correct option.\n"
                      + row["question"]+"\n"+"\n".join(row["options"])+"\nThe best answer is:")
            with torch.inference_mode():
                parts = []
                for i in range(0,128,16):
                    im, txt, _ = scorer(frames[i:i+16],prompt)
                    parts.append(im)
                x = torch.cat(parts)
                torch.manual_seed(42)
                ids = {"uniform":np.linspace(0,127,k).round().astype(int).tolist(),
                       "gift":sorted(select_keyframes(x,txt,k).tolist())}
                for method,weight in [("numpy",0),("time",0.5)]:
                    ids[method] = sorted(select(x.float().cpu().numpy(),txt.float().cpu().numpy(),
                                                k,seed=42,temporal=weight).tolist())
                entry = dict(qid=qid,video=row["videoID"],duration=row["duration"],
                             truth=row["answer"],indices=ids,pred={},raw={})
                cache = {}
                for m in METHODS:
                    key = tuple(ids[m])
                    if key not in cache:
                        cache[key] = answer(proc,model,[frames[j] for j in key],prompt)
                    entry["pred"][m],entry["raw"][m] = cache[key]
            dest.with_suffix(".tmp").write_text(json.dumps(entry))
            dest.with_suffix(".tmp").replace(dest)
            records.append(entry)
            print(len(records),qid,entry["pred"],"label",row["answer"])
    expected = 2700 if args.full else 6
    if len({r["qid"] for r in records}) != expected:
        raise RuntimeError("Unexpected question count")
    summary = {"n":len(records),"full":args.full,"frames":k,"model":name,
               "gpu":torch.cuda.get_device_name(),"torch":torch.__version__,
               "peak_allocated_GiB":round(torch.cuda.max_memory_allocated()/2**30,2),
               "accuracy_pct":{m:round(100*sum(r["pred"][m]==r["truth"] for r in records)/len(records),3)
                               for m in METHODS},
               "unparsed":{m:sum(r["pred"][m]=="?" for r in records) for m in METHODS}}
    (run/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),run)


if __name__=="__main__":
    main()
