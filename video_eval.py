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


def encode_video(scorer, frames):
    import torch
    # Same 16-frame chunks and normalization as the upstream SigLipScorer.
    parts = []
    for i in range(0, len(frames), 16):
        images = scorer.processor.image_processor(
            images=frames[i:i+16], return_tensors="pt")
        pixels = images["pixel_values"].to(scorer.model.device)
        pooled = scorer.model.vision_model(pixel_values=pixels, return_dict=True).pooler_output
        parts.append(pooled / pooled.norm(p=2, dim=-1, keepdim=True))
    return torch.cat(parts)


def text_chunks(ids, limit):
    # Reproduce ylnxxts/GIFT gift/siglip.py head/tail splitting, including overlap.
    size = ids.shape[-1]
    count = (size + limit - 1) // limit
    width = (size + count - 1) // count
    head, tail = [], []
    left, right = 0, size
    while left < right:
        head.append(ids[:,left:left+width])
        left += width
        if left < right:
            tail.append(ids[:,right-width:right])
            right -= width
    return head + tail[::-1]


def encode_query(scorer, prompt):
    import torch
    inputs = scorer.processor(text=scorer.clear_prompt(prompt), padding="max_length",
                              return_tensors="pt")
    chunks = text_chunks(inputs["input_ids"], scorer.max_position_embeddings)
    ids = torch.cat(chunks).to(scorer.model.device)
    pooled = scorer.model.text_model(input_ids=ids, return_dict=True).pooler_output
    return (pooled / pooled.norm(p=2, dim=-1, keepdim=True)).mean(dim=0, keepdim=True)


def generate_batch(proc, model, frames, keys, prompt):
    messages = [{"role":"user","content":[{"type":"video"},{"type":"text","text":prompt}]}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    videos = [np.stack([np.asarray(frames[j]) for j in key]) for key in keys]
    inputs = proc(text=[text]*len(keys), videos=videos, padding=True,
                  return_tensors="pt").to("cuda")
    out = model.generate(**inputs, do_sample=False, max_new_tokens=12)
    results = proc.batch_decode(out[:,inputs.input_ids.shape[1]:], skip_special_tokens=True)
    answers = []
    for result in results:
        hit = re.match(r"^\s*(?:[Tt]he (?:best )?answer is[: ]*)?[(\[]?([A-D])\b", result)
        answers.append((hit[1] if hit else "?", result))
    return answers


def answer_unique(ids, batch, predict, oom, clear):
    # Cache only inside one question. Identical indices for two different
    # questions do not imply the same answer.
    keys = list(dict.fromkeys(tuple(ids[m]) for m in METHODS))
    outputs = {}
    calls = 0
    while len(outputs) < len(keys):
        chunk = keys[len(outputs):len(outputs)+batch]
        try:
            values = predict(chunk)
        except oom:
            if len(chunk) == 1:
                raise
            batch = max(1, len(chunk)//2)
        else:
            if len(values) != len(chunk):
                raise RuntimeError("Batch output size mismatch")
            calls += 1
            outputs.update(zip(chunk,values))
            continue
        # Leave the exception context before releasing cached CUDA allocations.
        clear()
        print("GPU memory limit: reducing batch to", batch)
    return {m:outputs[tuple(ids[m])] for m in METHODS}, batch, calls


def reference_features(scorer, frames, prompt):
    """Use the upstream joint image/text forward for every chunk of every question."""
    import torch
    if len(frames) != 128:
        raise ValueError("Expected 128 candidate frames")
    parts = []
    for i in range(0, 128, 16):
        pooled, text, hidden = scorer(frames[i:i+16], prompt)
        parts.append(pooled)
        del hidden
    return torch.cat(parts), text


def serial_answers(ids, predict):
    answers = {}
    seen = {}
    for method in METHODS:
        key = tuple(ids[method])
        item, = predict([key])
        if key in seen and seen[key] != item[0]:
            raise RuntimeError("Inconsistent answers for identical inputs. Check GPU determinism.")
        answers[method] = item
        seen[key] = item[0]
    return answers


def main():
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from siglip import SigLipScorer
    from irreplaceability import select_keyframes
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--k", type=int, nargs="+", choices=[4,8,16,32], default=[8])
    parser.add_argument("--batch-size", type=int, choices=[1,2,3,4], default=1)
    parser.add_argument("--fast", action="store_true", help="experimental feature reuse and batching")
    parser.add_argument("--verify", action="store_true", help="check first new question against upstream")
    args = parser.parse_args()
    budgets = list(dict.fromkeys(args.k))
    root = Path(os.environ["GIFT_ROOT"])
    if not args.fast and args.batch_size != 1:
        parser.error("Batching requires --fast. For coursework use --full --k 8")
    protocol = f"fast-v1-b{args.batch_size}" if args.fast else "serial-v1"
    print("Evaluation protocol:",protocol)
    runs = {k:root/("full" if args.full else "pilot")/protocol/str(k) for k in budgets}
    for run in runs.values():
        run.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(root).free < 30*1024**3 and any(not (r/"summary.json").exists() for r in runs.values()):
        raise RuntimeError("Less than 30 GiB available")
    torch.manual_seed(42)
    name = "Qwen/Qwen2.5-VL-7B-Instruct"
    model = None
    records = {k:[] for k in budgets}
    batch = dict.fromkeys(budgets, args.batch_size)
    expected = 2700 if args.full else 6
    total = expected * len(budgets)
    cached = fresh = videos = calls = 0
    verify = args.verify and args.fast
    start = None
    for path, rows in samples(root, args.full):
        frames = x = features = None
        for row in rows:
            qid = row["question_id"]
            pending = []
            for k, run in runs.items():
                dest = run/(qid+".json")
                if not dest.exists():
                    pending.append((k,dest))
                    continue
                saved = json.loads(dest.read_text())
                if saved.get("protocol") != protocol or saved.get("k") != k:
                    raise RuntimeError(f"Checkpoint protocol mismatch: {dest}")
                if (saved["qid"], saved["video"], saved["truth"]) != (qid,row["videoID"],row["answer"]) or set(saved["pred"]) != set(METHODS):
                    raise RuntimeError(f"Invalid checkpoint {dest}")
                records[k].append(saved)
                cached += 1
            if not pending:
                continue
            if model is None:
                print("Loading SigLIP and", name)
                siglip = model_source(root, "google/siglip-so400m-patch14-384")
                local_name = model_source(root, name)
                scorer = SigLipScorer(device="cuda:0",model_path=siglip)
                proc = AutoProcessor.from_pretrained(local_name,max_pixels=896*896)
                proc.tokenizer.padding_side = "left"
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    local_name,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
                start = time.monotonic()
            prompt = ("Select the best answer to the following multiple-choice question based on the video. "
                      "Respond with only the letter (A, B, C, or D) of the correct option.\n"
                      + row["question"]+"\n"+"\n".join(row["options"])+"\nThe best answer is:")
            with torch.inference_mode():
                if frames is None:
                    print("Decoding", path.name)
                    frames = decode(path)
                    videos += 1
                if args.fast:
                    if x is None:
                        x = encode_video(scorer, frames)
                        features = x.float().cpu().numpy()
                    txt = encode_query(scorer, prompt)
                else:
                    x, txt = reference_features(scorer, frames, prompt)
                    features = x.float().cpu().numpy()
                if verify:
                    ref_x, ref_txt, _ = scorer(frames[:16],prompt)
                    torch.testing.assert_close(x[:16],ref_x)
                    torch.testing.assert_close(txt,ref_txt)
                    del ref_x, ref_txt, _
                    print("SigLIP check passed")
                query = txt.float().cpu().numpy()
                for k,dest in pending:
                    torch.manual_seed(42)
                    ids = {"uniform":np.linspace(0,127,k).round().astype(int).tolist(),
                           "gift":sorted(select_keyframes(x,txt,k).tolist())}
                    for method,weight in [("numpy",0),("time",0.5)]:
                        ids[method] = sorted(select(features,query,k,seed=42,temporal=weight).tolist())

                    def predict(keys):
                        return generate_batch(proc,model,frames,keys,prompt)

                    for chosen in ids.values():
                        if len(chosen)!=k or chosen!=sorted(set(chosen)) or min(chosen)<0 or max(chosen)>=128:
                            raise ValueError(f"Invalid selection: {qid} {chosen}")
                    if args.fast:
                        answers,batch[k],n_calls = answer_unique(
                            ids,batch[k],predict,torch.cuda.OutOfMemoryError,torch.cuda.empty_cache)
                    else:
                        answers = serial_answers(ids, predict)
                        n_calls = len(METHODS)
                    if verify:
                        if n_calls < len(set(map(tuple,ids.values()))):
                            serial,_,_ = answer_unique(ids,1,predict,torch.cuda.OutOfMemoryError,torch.cuda.empty_cache)
                            if any(answers[m][0]!=serial[m][0] for m in METHODS):
                                raise RuntimeError("Batch/serial answers differ. Retry with --batch-size 1")
                            print("Batch/serial answer check passed")
                        verify = False
                    entry = dict(protocol=protocol,k=k,qid=qid,video=row["videoID"],duration=row["duration"],
                                 truth=row["answer"],indices=ids,
                                 pred={m:a[0] for m,a in answers.items()},
                                 raw={m:a[1] for m,a in answers.items()},
                                 batch_limit=batch[k],generation_calls=n_calls)
                    dest.with_suffix(".tmp").write_text(json.dumps(entry))
                    dest.with_suffix(".tmp").replace(dest)
                    records[k].append(entry)
                    fresh += 1
                    calls += n_calls
                    done = fresh+cached
                    elapsed = time.monotonic()-start
                    print(f"[{done}/{total}] k={k} {qid} {entry['pred']} label={row['answer']} "
                          f"batch_limit={batch[k]} calls={n_calls} avg={elapsed/fresh:.2f}s "
                          f"ETA~{(total-done)*elapsed/fresh/60:.1f}min")
    print(f"Session: decoded={videos}, new={fresh}, resumed={cached}, generation_calls={calls}")
    for k, group in records.items():
        write_summary(group, expected, args.full, k, name, runs[k], torch)


def write_summary(records, expected, full, k, name, run, torch):
    if len({r["qid"] for r in records}) != expected:
        raise RuntimeError("Unexpected question count")
    summary = {"protocol":run.parent.name,"n":len(records),"full":full,"frames":k,"model":name,
               "gpu":torch.cuda.get_device_name(),"torch":torch.__version__,
               "peak_allocated_GiB":round(torch.cuda.max_memory_allocated()/2**30,2),
               "accuracy_pct":{m:round(100*sum(r["pred"][m]==r["truth"] for r in records)/len(records),3)
                               for m in METHODS},
               "unparsed":{m:sum(r["pred"][m]=="?" for r in records) for m in METHODS}}
    if all("indices" in r for r in records):
        summary["gift_numpy_identical_frames"] = sum(r["indices"]["gift"]==r["indices"]["numpy"] for r in records)
        summary["gift_numpy_identical_valid_answers"] = sum(r["pred"]["gift"]==r["pred"]["numpy"]!="?" for r in records)
    for duration in ("short","medium","long"):
        subset = [r for r in records if r.get("duration")==duration]
        if subset:
            summary[duration] = dict(n=len(subset),accuracy_pct={
                m:round(100*sum(r["pred"][m]==r["truth"] for r in subset)/len(subset),3)
                for m in METHODS})
    (run/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),run)


if __name__=="__main__":
    main()
