# -*- coding: utf-8 -*-
"""CelesVoice FullRef Local 1.0 | Windows x64 | Python 3.10+
Run Start.cmd or python CelesVoice_Local.py. CLI: python CelesVoice_Local.py --help
Inference: https://github.com/Aratako/Irodori-TTS (version pinned below).
"""
from __future__ import annotations
import argparse, array, base64, contextlib, datetime, gzip, hashlib, io, json
import os, re, shutil, subprocess, sys, tempfile, threading, uuid, wave, zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
LOCAL = HERE / ".runtime"
DEFAULT_OUT = HERE / "output"
STOP = threading.Event()
def local_file(path, label):
    p=Path(path).expanduser().resolve()
    check(bool(path) and p.is_file() and p.stat().st_size>0, f"找不到{label}。")
    return p


def child_env():
    # Forward only platform/runtime settings required by Git, uv, FFmpeg and PyTorch.
    allow = set(("PATH PATHEXT SYSTEMROOT WINDIR COMSPEC TEMP TMP TMPDIR HOME USERPROFILE "
                 "HOMEDRIVE HOMEPATH LOCALAPPDATA APPDATA PROGRAMFILES PROGRAMFILES(X86) "
                 "PROGRAMDATA PROGRAMW6432 PROCESSOR_ARCHITECTURE NUMBER_OF_PROCESSORS "
                 "LANG LC_ALL LC_CTYPE LD_LIBRARY_PATH LIBRARY_PATH CUDA_PATH CUDA_HOME "
                 "CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES NVIDIA_DRIVER_CAPABILITIES "
                 "SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE").split())
    env = {k:v for k,v in os.environ.items() if k.upper() in allow}
    env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_TELEMETRY="1",
               DO_NOT_TRACK="1",WANDB_MODE="disabled",GIT_TERMINAL_PROMPT="0",
               PIP_NO_INPUT="1",PIP_DISABLE_PIP_VERSION_CHECK="1",PIP_CONFIG_FILE=os.devnull)
    return env

def error_kind(message):
    msg=str(message).lower()
    if "out of memory" in msg or "顯存不足" in msg: return "記憶體不足"
    if "ffmpeg" in msg or "vorbis" in msg or "音訊" in msg: return "音訊處理失敗"
    if "no space left" in msg or "disk full" in msg: return "儲存空間不足"
    if "timeout" in msg or "connection" in msg: return "連線或下載失敗"
    if "permission denied" in msg or "access is denied" in msg: return "存取權限不足"
    if "modulenotfounderror" in msg or "importerror" in msg: return "缺少執行環境套件"
    return "合成失敗"

def get_env():
    env=child_env()
    for k in ("PYTHONHOME","PYTHONPATH","VIRTUAL_ENV","UV_PROJECT_ENVIRONMENT","UV_PYTHON",
              "UV_EXTRA_INDEX_URL","UV_INDEX_URL","UV_DEFAULT_INDEX","PYTORCH_CUDA_ALLOC_CONF"):
        env.pop(k,None)
    env.update(PYTHONUTF8="1",PYTHONIOENCODING="utf-8",PYTHONUNBUFFERED="1",PYTORCH_ALLOC_CONF="expandable_segments:True",
               OMP_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_PROGRESS_BARS="1",HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DOWNLOAD_TIMEOUT="240",
               HF_HOME=str(LOCAL/"hf"),UV_CACHE_DIR=str(LOCAL/"uv-cache"),UV_HTTP_TIMEOUT="300",
               UV_PYTHON_INSTALL_DIR=str(LOCAL/"python"),UV_LINK_MODE="copy",GIT_TERMINAL_PROMPT="0")
    return env

def prepare_tools(device):
    global PY, FF, ENV, REPO
    LOCAL.mkdir(parents=True,exist_ok=True)
    ENV=get_env()
    REPO=LOCAL/("irodori-"+GIT_REV[:12])
    venv=LOCAL/("env-"+device)
    PY=venv/"Scripts"/"python.exe"
    ENV["UV_PROJECT_ENVIRONMENT"]=str(venv)
    ready=venv/"cv-ready.txt"
    def run(cmd,cwd=LOCAL,capture=False):
        if STOP.is_set(): raise InterruptedError("已取消準備。")
        r=subprocess.run(list(map(str,cmd)),cwd=cwd,env=ENV,check=True,encoding="utf-8",errors="replace",
                         stdout=subprocess.PIPE if capture else None)
        return r.stdout.strip() if capture else None
    stamp=GIT_REV+":"+device+":1"
    if not (PY.is_file() and (REPO/"uv.lock").is_file() and ready.is_file() and ready.read_text()==stamp):
        print("首次使用此裝置，準備本機模型環境。需下載數 GB，請保持網路連線。")
        check(shutil.which("git"),"請先安裝 Git for Windows，再重新啟動程式。")
        uv=shutil.which("uv")
        if not uv:
            uvdir=LOCAL/"tools"
            uv=uvdir/"Scripts"/"uv.exe"
            if not uv.is_file():
                run([sys.executable,"-m","pip","install","--disable-pip-version-check","--no-cache-dir",
                     "--target",uvdir,"--upgrade","uv==0.14.0"])
                if not uv.is_file(): uv=next(uvdir.rglob('uv.exe'),None)
            check(uv and Path(uv).is_file(),"找不到 uv，請安裝 uv 後重試。")
        REPO.mkdir(exist_ok=True)
        if not (REPO/".git").is_dir():
            run(["git","init","-q"],REPO)
        if not (REPO/"uv.lock").is_file():
            run(["git","fetch","--depth=1","https://github.com/Aratako/Irodori-TTS.git",GIT_REV],REPO)
            run(["git","checkout","--detach","FETCH_HEAD"],REPO)
        check(run(["git","rev-parse","HEAD"],REPO,True)==GIT_REV,"Irodori 原始碼版本不符。請改用新的程式目錄。")
        run([uv,"sync","--python","3.12","--extra","cu128" if device=="cuda" else "cpu","--frozen","--no-progress"],REPO)
        run([uv,"pip","install","--python",PY,"imageio-ffmpeg==0.6.0"],REPO)
        run([PY,"-c","import torch,soundfile,imageio_ffmpeg; from irodori_tts.inference_runtime import InferenceRuntime,RuntimeKey,SamplingRequest"],REPO)
        atomic(ready,stamp.encode())
    FF=shutil.which("ffmpeg") or run([PY,"-c","import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],REPO,True)
    check(Path(FF).is_file(),"找不到 FFmpeg。")
    if device=="cuda":
        run([PY,"-c","import torch\nif not torch.cuda.is_available(): raise SystemExit('無法啟用 CUDA，請更新 NVIDIA 驅動或切換 CPU')\nassert torch.ones(1,device='cuda').item()==1"],REPO)
    print("本機環境就緒。",device)

def inspect_pcm(reader,chunk_sec):
    rate=reader.getframerate()
    frames=reader.getnframes()
    check((rate,reader.getnchannels(),reader.getsampwidth())==(48000,1,2),"參考音訊需為 48 kHz 單聲道 PCM。")
    check(frames>=rate,"參考錄音至少需要一秒。")
    limit=rate*chunk_sec
    count=(frames+limit-1)//limit
    lengths=[(i+1)*frames//count-i*frames//count for i in range(count)]
    h=hashlib.sha256()
    peak=0
    for n in lengths:
        if STOP.is_set(): raise InterruptedError("已停止。")
        pcm=reader.readframes(n)
        check(len(pcm)==2*n,"參考音訊未讀完整。")
        h.update(pcm)
        buf=array.array("h",pcm)
        if sys.byteorder!="little":buf.byteswap()
        peak=max(peak,max(buf),-min(buf))
    check(peak>50,"整份錄音接近靜音。")
    check(reader.tell()==sum(lengths)==frames and max(lengths)<=limit,"分段覆蓋異常。")
    return dict(pcm=h.hexdigest(),samples=frames,rate=rate,lengths=lengths,peak=peak)

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def freeze(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())

def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp-" + uuid.uuid4().hex)
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def zip_member(z, name, limit):
    info = z.getinfo(name)
    check(not info.is_dir() and 0 < info.file_size <= limit, f"ZIP 檔案大小異常 {name}")
    return z.read(info)

def load_script(raw):
    data, ids, names = [], set(), set()
    for n, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        check(isinstance(r,dict) and {"block","text","file"} <= set(r), f"第 {n} 行缺少 block、file 或 text。請使用 Amane.jsonl。")
        i, text, name = r["block"], r["text"], r["file"]
        check(type(i) is int and 0<i<10**7 and i not in ids, f"第 {n} 行的段號不正確或重複。")
        check(isinstance(text,str) and 0<len(text.strip())<=3000, f"第 {n} 行的文字為空或過長。")
        check(isinstance(name,str) and re.fullmatch(r'[A-Za-z0-9_-]{1,100}\.ogg',name) and name.lower() not in names, f"第 {n} 行的 OGG 檔名不合法或重複。")
        check(not is_reserved(name), f"第 {n} 行使用了 Windows 保留檔名。")
        ids.add(i); names.add(name.lower())
        data.append(dict(block=i, text=text, file=name))
    check(data, "清單沒有台詞。")
    return sorted(data, key=lambda r:r["block"])

def sayable(s):
    return any(ch.isalnum() for ch in s)

def import_dialogue(p):
    kind=p.suffix.lower()
    check(kind in (".jsonl",".ipynb"), "請提供 JSONL 或原版 JP4 FullRef Notebook。")
    check(p.stat().st_size <= 32*1024**2, "提供檔案超過 32 MiB。請改用純文字 JSONL。")
    if kind == ".jsonl":
        return p.read_bytes()
    book=json.loads(p.read_text(encoding="utf-8-sig"))
    pattern=r'raw\s*=\s*gzip\.decompress\(base64\.b64decode\("""([a-zA-Z0-9+/=\s]+)"""\)\)'
    blobs=[]
    for c in book.get("cells",[]):
        if c.get("cell_type")=="code":
            blobs.extend(re.findall(pattern,"".join(c.get("source",[]))))
    check(len(blobs)==1,"未找到唯一的 JP4 內嵌清單。請提供原版 FullRef 或 JSONL，不能選取不含台詞的公開版。")
    compressed=base64.b64decode("".join(blobs[0].split()),validate=True)
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as f:
        data=f.read(8*1024**2+1)
    check(sha(data)==JP4_HASH,"內建清單不符合原版 JP4。自訂文字請使用 JSONL。")
    return data

JP4_HASH="c72eb4a995bdf407a66cf9584153a4da613216a354b7090b05e0310ffe3232f6"

GIT_REV = "ee0d11b343646317a147f5ffc7afc01452ed309b"
VERSIONS = {
    "Small-MF": ("Aratako/Irodori-TTS-v5-Small-MF","c11b228953b63bd2d6eaaa214045988ed954c42e",4),
    "Small-RF": ("Aratako/Irodori-TTS-v5-Small","041d283300abd513046421c706165700e0b2c1dd",40)
}
CODEC_ID, CODEC_REV = "Aratako/Semantic-DACVAE-Japanese-32dim","2ad9673b0a5e8c81a387e50fe5a83b5d9af97444"

def copy_adapter(p, out):
    out.mkdir(exist_ok=True)
    required = ["adapter_config.json","adapter_model.safetensors"]
    optional = ["irodori_lora_metadata.json"]
    if p.is_dir():
        for name in required + optional:
            f = p / name
            if f.is_file():
                shutil.copyfile(f,out/name)
    else:
        check(zipfile.is_zipfile(p), "LoRA 請提供 ZIP 或 adapter 目錄。")
        with zipfile.ZipFile(p) as z:
            found = [n for n in z.namelist() if PurePosixPath(n).name==required[0]]
            check(len(found)==1,"ZIP 內需要唯一的 adapter_config.json。")
            for name in required + optional:
                member = str(PurePosixPath(found[0]).with_name(name))
                if member in z.namelist():
                    (out/name).write_bytes(zip_member(z,member,512*1024**2))
    check(all((out/n).is_file() and (out/n).stat().st_size>0 for n in required), "找不到 adapter_config.json 或 adapter_model.safetensors。")
    return {p.name:sha(p.read_bytes()) for p in out.iterdir() if p.is_file()}



def conditions(args):
    global VOICE, SOURCE, CONDITIONS, FULL_REF
    VOICE=args.mode
    CHUNK_SECONDS=args.chunk
    ASSETS=SESSION
    FULL_REF=None
    CONDITIONS,SOURCE={},dict(mode=VOICE)
    if VOICE=="speaker":
        src = local_file(args.voice,"聲線嵌入")
        check(src.name.endswith(".speaker.safetensors"), "請選取以 .speaker.safetensors 結尾的聲線嵌入檔。")
        embed = ASSETS / "voice.speaker.safetensors"
        shutil.copyfile(src, embed)
        SOURCE["embedding"] = sha(embed.read_bytes())
        CONDITIONS["ref_embed"] = str(embed)
        print("已載入聲線嵌入。")
    else:
        check(isinstance(CHUNK_SECONDS,int) and 2<=CHUNK_SECONDS<=30,"每段請填 2 到 30 秒。")
        src = local_file(args.voice,"參考錄音")
        ref = ASSETS/"full-reference.wav"
        # 只轉換音軌格式，不裁切、去靜音或抽樣。
        subprocess.run([FF,"-nostdin","-hide_banner","-loglevel","error","-xerror","-y","-i",str(src),
                        "-map","0:a:0","-ar","48000","-ac","1","-c:a","pcm_s16le",str(ref)],check=True,env=child_env())
        with wave.open(str(ref),"rb") as reader:
            info=inspect_pcm(reader,CHUNK_SECONDS)
        SOURCE.update(full_reference="concat-dacvae-v1",chunk_sec=CHUNK_SECONDS,pcm=info["pcm"],
                      samples=info["samples"],rate=info["rate"])
        FULL_REF=dict(info,path=str(ref))
        seconds=info["samples"]/info["rate"]
        print(f"完整錄音 {seconds:.3f} 秒 ｜ 共 {len(info['lengths'])} 段 ｜ 每段最多 {CHUNK_SECONDS} 秒")
        print(f"涵蓋 {sum(info['lengths']):,} / {info['samples']:,} 個樣本。首次合成時依序編碼並合併。")
        if seconds>120:
            print("參考錄音超過 120 秒，音色及顯存需求請以試聽為準。")
        if VOICE=="lora_reference":
            a = Path(args.lora).expanduser().resolve()
            SOURCE["lora"] = copy_adapter(a,ASSETS/"adapter")
            CONDITIONS["lora_adapter"] = str(ASSETS/"adapter")
            print("已讀取 LoRA adapter。")

def prepare(r):
    i = r["block"]
    s = TEXT_EDITS.get(i, r["text"])
    take = RETAKES.get(i,0)
    check(isinstance(s,str) and 0<len(s.strip())<=3000 and type(take) is int and 0<=take<100000, f"第 {i} 段修改內容或重錄次數不合法。")
    text = "".join(x.strip() for x in s.splitlines()).replace("，","、")
    text = re.sub("[♡♥★]", "", text).strip()
    seed = (int(SEED)+i+take*1000003) % (2**31-1)
    key = freeze([RUN_ID,i,r["file"],text,seed])[:32]
    return dict(block=i,file=r["file"],text=text,seed=seed,key=key,
                skip=(not text or (SKIP_PUNCTUATION and not sayable(text))))

def valid_ogg(data):
    return data.startswith(b"OggS") and b"\x01vorbis" in data[:256] and len(data)>500

def remember(r, data):
    check(valid_ogg(data), "產生的內容不是有效的 Ogg Vorbis。")
    digest = sha(data)
    p = CACHE / (r["key"]+"_"+digest+".ogg")
    atomic(p,data)
    DONE[r["key"]] = p
    ERRORS.pop(r["key"],None)

def verified(r):
    p = DONE.get(r["key"])
    if p is None or not p.is_file():
        DONE.pop(r["key"],None)
        return None
    data = p.read_bytes()
    if valid_ogg(data) and sha(data)==p.stem.split("_")[-1]:
        return data
    DONE.pop(r["key"],None)
    return None

def restore(p):
    added = 0
    with zipfile.ZipFile(p) as z:
        check("CelesVoice/progress.json" in z.namelist(), "請選擇先前匯出的進度 ZIP。")
        prev = json.loads(zip_member(z, "CelesVoice/progress.json", 16*1024**2))
        check(prev.get("script")=="JP4-Story-"+SCRIPT_HASH,"這份進度 ZIP 與當前台詞清單不符，請選擇同一份清單產生的 ZIP。")
        check(prev.get("run")==RUN_ID,"模型、聲線或合成設定不同，無法合併。請恢復原設定再試。")
        for r in ACTIVE:
            item = prev["completed"].get(r["file"])
            if not item or item["key"]!=r["key"] or r["key"] in DONE:
                continue
            audio = zip_member(z,"www/audio/voice/"+r["file"],32*1024**2)
            check(sha(audio)==item["sha256"], f"{r['file']} 校驗失敗，請檢查 ZIP。")
            remember(r,audio)
            added += 1
    print("從 ZIP 新增",added,"段。")

def choose(expr):
    if not expr.strip():
        return list(ACTIVE)
    wanted = []
    for pair in re.split(r"[,，、 \t]+",expr.strip()):
        check(re.fullmatch(r"\d+(-\d+)?",pair), "請輸入段號，例如 1,3,7-12。")
        nums = list(map(int,pair.split("-")))
        check(1<=nums[0]<=nums[-1]<=max(JOBS) and nums[-1]-nums[0]<100000,"段號範圍不合法。")
        wanted.extend(range(nums[0],nums[-1]+1))
    missing_ids = [i for i in wanted if i not in ALL_IDS]
    if missing_ids:
        print("略過已排除或不存在的段號",missing_ids[:20])
        wanted = [i for i in wanted if i in ALL_IDS]
    skipped = [i for i in wanted if JOBS[i]["skip"]]
    if skipped:
        print("略過純標點",skipped[:20])
    return [JOBS[i] for i in dict.fromkeys(wanted) if not JOBS[i]["skip"]]


def export_zip():
    check(DONE, "尚未有音檔。請先試聽或匯入進度。")
    completed, report = {}, ["段號\t狀態\t音檔\t說明"]
    target = SESSION / ("pack-"+uuid.uuid4().hex+".tmp")
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for i, r in JOBS.items():
            data = None if r["skip"] else verified(r)
            reason = ""
            if data is not None:
                state = "完成"
                z.writestr("www/audio/voice/"+r["file"],data)
                completed[r["file"]] = dict(key=r["key"],sha256=sha(data))
            elif r["skip"]:
                state = "純標點"
            elif r["key"] in ERRORS:
                state = "失敗"
                reason = "未完成，請重試"
            else:
                state = "待生成"
            report.append(f"{i:04d}\t{state}\t{r['file']}\t{reason}")
        check(completed,"沒有通過驗證的音檔。請再執行合成。")
        meta = dict(script="JP4-Story-"+SCRIPT_HASH,run=RUN_ID,model=CHOICE,steps=STEPS,completed=completed)
        z.writestr("CelesVoice/progress.json",json.dumps(meta,ensure_ascii=False,indent=2).encode("utf8"),compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("CelesVoice/report.tsv",("\r\n".join(report)+"\r\n").encode("utf-8-sig"),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as z:
        check(z.testzip() is None and len(z.namelist())==len(completed)+2,"ZIP 驗證失敗。")
    tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = EXPORTS/f"CelesVoice_{PROJECT}_{len(completed):04d}_{tag}_{uuid.uuid4().hex[:4]}.zip"
    verify_zip(target)
    target.replace(path)
    print(f"已打包 {len(completed):,} 段，剩餘 {len(ACTIVE)-len(completed):,} 段，另有 {len(JOBS)-len(ACTIVE)} 段純標點。")
    print(f"已建立 ZIP（{path.stat().st_size/2**20:.1f} MiB）")
    return path

def verify_zip(remote):
    expected={r["file"]:r["key"] for r in JOBS.values()}
    with zipfile.ZipFile(remote) as z:
        meta=json.loads(z.read("CelesVoice/progress.json"))
        check(meta["script"]=="JP4-Story-"+SCRIPT_HASH and meta["run"]==RUN_ID,"進度版本不符。")
        completed=meta["completed"]
        names={"www/audio/voice/"+x for x in completed}|{"CelesVoice/progress.json","CelesVoice/report.tsv"}
        check(len(z.infolist())==len(names) and set(z.namelist())==names,"封裝檔名不符。")
        report=z.read("CelesVoice/report.tsv").decode("utf-8-sig").splitlines()[1:]
        good={line.split("\t")[2] for line in report if "\t完成\t" in line}
        check(len(report)==len(expected) and good==set(completed),"報告與音檔不符。")
        for n,v in completed.items():
            data=z.read("www/audio/voice/"+n)
            check(n in expected and expected[n]==v["key"] and sha(data)==v["sha256"] and valid_ogg(data),f"配音校驗失敗 {n}")
    print("本機 ZIP 已逐檔核對",len(completed),"段。")
    return bool(ACTIVE) and {r["file"] for r in ACTIVE}==set(completed)



def make_plan(args):
    global MODEL_ID,MODEL_REV,STEPS,PROFILE,CHOICE,RUN_ID,CACHE,ALL_IDS,JOBS,ACTIVE,DONE,ERRORS,SEED,STYLE,DURATION_SCALE,SKIP_PUNCTUATION,TEXT_EDITS,RETAKES
    SEED=args.seed
    STYLE=args.style
    DURATION_SCALE=args.scale
    MODEL=args.model
    SKIP_PUNCTUATION=True
    TEXT_EDITS={}
    RETAKES={}
    if args.edits:
        edits=json.loads(local_file(args.edits,"重錄設定").read_text(encoding="utf-8-sig"))
        TEXT_EDITS={int(i):t for i,t in edits.get("text_edits",{}).items()}
        RETAKES={int(i):t for i,t in edits.get("retakes",{}).items()}
    check(0.5<=DURATION_SCALE<=2 and 0<=SEED<2**31,"請使用 0.5–2.0 倍時長和非負的 31 位元種子。")
    check(MODEL in ("auto","Small-MF","Small-RF"),"請選擇模型。")
    CHOICE = ("Small-MF" if VOICE=="reference" else "Small-RF") if MODEL=="auto" else MODEL
    check(CHOICE=="Small-RF" or VOICE=="reference","既有的 RF 訓練成果請搭配 Small-RF 或 auto。")
    MODEL_ID, MODEL_REV, STEPS = VERSIONS[CHOICE]
    PROFILE = dict(format=1, code=GIT_REV, model=MODEL_REV, codec=CODEC_REV, voice=SOURCE, style=STYLE.strip(),
                   steps=STEPS, seed=int(SEED), scale=float(DURATION_SCALE), output="vorbis-q5")
    RUN_ID = freeze(PROFILE)[:16]
    CACHE = ROOT / RUN_ID / "cache"
    CACHE.mkdir(parents=True,exist_ok=True)
    ALL_IDS = {r["block"] for r in ROWS}
    check((set(TEXT_EDITS)|set(RETAKES))<=ALL_IDS, "修改清單含有不存在的台詞段號。")

    JOBS = {r["block"]:prepare(r) for r in ROWS}
    ACTIVE = [r for r in JOBS.values() if not r["skip"]]
    check(ACTIVE,"沒有可朗讀的台詞，請檢查清單。")
    # 進度檔名同時記錄請求與音訊指紋。匯出時才換回遊戲的精確檔名。
    DONE, ERRORS = {}, {}
    if (CACHE.parent/"errors.json").is_file():
        ERRORS = {k:"前次合成失敗" for k in json.loads((CACHE.parent/"errors.json").read_text(encoding="utf-8")) if re.fullmatch("[a-f0-9]{32}",k)}
    keys = {r["key"]:r for r in ACTIVE}
    existing = list(CACHE.glob("*.ogg"))
    for p in existing:
        key = p.stem.split("_")[0]
        if key in keys and key not in DONE and re.fullmatch("[a-f0-9]{32}_[a-f0-9]{64}",p.stem):
            DONE[key] = p
            if verified(keys[key]) is not None:
                ERRORS.pop(key,None)
    if args.restore:restore(local_file(args.restore,"進度 ZIP"))
    print(f"{CHOICE} · {STEPS} 步")
    print(f"已完成 {len(DONE):,} ／ {len(ACTIVE):,}　待生成 {len(ACTIVE)-len(DONE):,}　略過純標點 {len(JOBS)-len(ACTIVE)}")
    print("進度已在專案內建立。")

WORKER = r'''
import sys, json, gc, io, subprocess
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from huggingface_hub import hf_hub_download
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
stage = Path(cfg["stage"])
def emit(kind, **fields):
    print("@@CV " + json.dumps(dict(kind=kind, **fields),ensure_ascii=False),flush=True)

def get(repo, rev, name):
    local=Path(cfg["models"])/rev/name
    if local.is_file() and local.stat().st_size>0:
        return str(local)
    return hf_hub_download(repo_id=repo, token=False, revision=rev, filename=name, local_dir=str(Path(cfg["models"])/rev))

emit("note", msg="檢查模型、tokenizer 和 DACVAE。第一次需要下載，之後會沿用快取。")
checkpoint = get(cfg["model"], cfg["rev"], "model.safetensors")
for name in ("tokenizer/tokenizer.json","tokenizer/tokenizer_config.json"):
    get(cfg["model"],cfg["rev"],name)
codec = get(cfg["codec"],cfg["codec_rev"],"weights.pth")
cpu=cfg["backend"]=="cpu"
prec = "fp32" if cpu else "bf16" if torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported() else "fp16"
rt = None
low, device, size = cfg["low"], cfg["device"], cfg["size"]
failures = 0

def load():
    emit("note",msg=f"載入模型 {prec} ｜codec {device} ｜低顯存 {low} ｜每批 {size} 段")
    return InferenceRuntime.from_key(RuntimeKey(
        checkpoint=str(checkpoint), codec_repo=str(codec), model_device=cfg["backend"], model_precision=prec,
        codec_device=device, codec_precision="fp32", low_vram=low, pin_memory=False,
        model_fp16_accum=False, attention_precision="fp16"))

def oom(e):
    s = str(e).lower()
    return isinstance(e,torch.cuda.OutOfMemoryError) or ("out of memory" in s and "cuda" in s)

def cleanup():
    gc.collect()
    if not cpu: torch.cuda.empty_cache()

def load_safe():
    global low,device,size
    try:
        return load()
    except Exception as e:
        if not oom(e) or (device=="cpu" and low):
            raise
    cleanup()
    low, device, size = True, "cpu", 1
    emit("note",msg="模型載入時顯存不足，改為 CPU 編解碼並重試。")
    return load()


def build_reference(runtime, spec):
    import hashlib, wave
    count=len(spec["lengths"])
    parts=[]
    h=hashlib.sha256()
    total=0
    rate=spec["rate"]
    # 以相同倍率處理整份錄音，保留各段之間原有音量差，避免放大無聲片段。
    gain=min(8.0,0.95*32768/spec["peak"])/32768
    with wave.open(spec["path"],"rb") as reader, torch.inference_mode():
        if (reader.getnframes(),reader.getframerate(),reader.getnchannels(),reader.getsampwidth())!=(spec["samples"],rate,1,2):
            raise RuntimeError("參考 WAV 已改變，請重新載入。")
        if callable(getattr(runtime,"_use_weights",None)):
            runtime._use_weights("codec")
        for idx,n in enumerate(spec["lengths"],1):
            pcm=reader.readframes(n)
            if n<=0 or len(pcm)!=2*n:
                raise RuntimeError("無法完整讀取錄音第 %d 段"%idx)
            h.update(pcm)
            x=np.frombuffer(pcm,dtype="<i2").astype("float32")
            x*=gain
            wav=torch.from_numpy(x).reshape(1,1,-1)
            z=runtime.codec.encode_waveform(wav,sample_rate=rate,normalize_db=None,ensure_max=True)
            piece=z.detach().cpu().float()
            del z,wav,x
            if piece.ndim!=3 or piece.shape[0]!=1 or piece.shape[1]<1 or piece.shape[2]!=32 or not torch.isfinite(piece).all().item():
                raise RuntimeError(f"第 {idx} 段的 DACVAE 特徵異常，停止以免漏段。")
            parts.append(piece)
            total+=n
            if idx in (1,count) or idx%10==0:
                emit("note",msg=f"參考編碼 {idx}/{count} ｜ {total/rate:.3f} 秒")
        if total!=spec["samples"] or reader.tell()!=total or h.hexdigest()!=spec["pcm"]:
            raise RuntimeError("參考錄音覆蓋檢查失敗，停止合成。")
        # 依時間順序合併 (1,T,32)，轉成官方 ref_latent 使用的 (T,32)。
        latent=torch.cat(parts,dim=1).squeeze(0).contiguous()
        if latent.shape[0]!=sum(a.shape[1] for a in parts):
            raise RuntimeError("合併後的參考長度異常。")
        target=stage/"full_reference.pt"
        torch.save(latent,target)
        emit("note",msg=f"已合併 {count}/{count} 段，共 {total/rate:.3f} 秒，{latent.shape[0]:,} 個特徵幀。已解除參考長度限制。")
        return dict(ref_latent=str(target),max_ref_seconds=0.0)

def prepare_full_reference():
    global rt,low,device,size
    ref=cfg.get("full_ref")
    if not ref:
        return
    if any(k in cfg["conditions"] for k in ("ref_wav","ref_wavs","ref_latent","ref_latents","ref_embed")):
        raise RuntimeError("請勿同時使用其他參考來源。")
    try:
        cond=build_reference(rt,ref)
    except Exception as exc:
        if not oom(exc) or device=="cpu":
            raise
        cond=None
    if cond is None:
        rt=None
        cleanup()
        low,device,size=True,"cpu",1
        emit("note",msg="參考編碼時顯存不足，改用 CPU 編解碼，重新編碼全部片段。")
        rt=load()
        cond=build_reference(rt,ref)
    cfg["conditions"].update(cond)
    cleanup()

def request(r):
    return SamplingRequest(text=r["text"], seed=r["seed"], num_steps=cfg["steps"],
        style_caption=cfg["style"] or None, duration_scale=cfg["scale"], num_candidates=1,
        rf_cuda_graph=False, mf_cuda_graph=False, **cfg["conditions"])

def encode(res):
    x = res.audio.detach().float().cpu().numpy().reshape(-1)
    sr = int(res.sample_rate)
    if not sr or x.size < 0.08 * sr or not np.isfinite(x).all():
        raise ValueError("輸出過短或數值異常")
    peak = float(np.abs(x).max())
    if peak < 1e-4:
        raise ValueError("輸出接近靜音")
    x = np.ascontiguousarray(x / max(1.,peak/0.975), dtype="<f4")
    proc = subprocess.run([cfg["ff"],"-hide_banner","-loglevel","error","-f","f32le","-ar",str(sr),"-ac","1","-i","pipe:0",
                          "-c:a","libvorbis","-q:a","5","-f","ogg","pipe:1"], input=x.tobytes(),capture_output=True)
    if proc.returncode:
        if b"libvorbis" not in proc.stderr: raise ValueError(proc.stderr.decode(errors="replace")[-500:])
        fallback=io.BytesIO()
        sf.write(fallback,x,sr,format="OGG",subtype="VORBIS")
        proc.stdout=fallback.getvalue()
    y, rate = sf.read(io.BytesIO(proc.stdout),dtype="float32")
    if rate!=sr or abs(y.size-x.size)>sr*0.1 or y.size==0 or not np.isfinite(y).all() or np.max(np.abs(y))<1e-5:
        raise ValueError("OGG 解碼檢查失敗")
    return proc.stdout, round(y.size/sr,3)

def fail(r,reason):
    global failures
    failures += 1
    emit("fail",block=r["block"],msg=reason[:600])
    if failures>=3:
        raise RuntimeError("連續 3 段失敗，暫停以免浪費 GPU 時間。請檢查第一則錯誤。")

def process_group(group):
    global rt, low, device, size, failures
    issue = None
    try:
        results = rt.synthesize_batch([request(r) for r in group])
        if len(results)!=len(group):
            raise RuntimeError("合成結果數不符")
    except Exception as e:
        issue = (oom(e),type(e).__name__+": "+str(e))
    if issue:
        is_oom, reason = issue
        cleanup()
        if len(group)>1:
            if is_oom:
                size = min(size,max(1,len(group)//2))
                emit("note",msg=f"顯存不足，後續每批縮至 {size} 段。")
            else:
                emit("note",msg="這批無法一起合成，逐段重試。")
            if is_oom:
                pos = 0
                while pos < len(group):
                    part = group[pos:pos+size]
                    process_group(part)
                    pos += len(part)
            else:
                for row in group:
                    process_group([row])
            return
        if is_oom and (device!="cpu" or not low):
            emit("note",msg="顯存不足。釋放模型，啟用低顯存、CPU 編解碼與單段重試。")
            rt = None
            cleanup()
            low,device,size = True,"cpu",1
            rt = load()
            process_group(group)
            return
        if is_oom and cfg.get("full_ref"):
            raise RuntimeError("完整參考音訊在單句、低顯存模式下仍超出容量。請改用更大顯存或較短的參考音訊，已完成檔案保留。")
        fail(group[0],reason)
        return
    if cfg.get("full_ref"):
        for result in results:
            for note in (getattr(result,"messages",None) or []):
                if "trim" in str(note).lower() and "reference" in str(note).lower():
                    raise RuntimeError("偵測到模型裁切參考特徵，已暫停合成。")
    for r,res in zip(group,results):
        try:
            data, seconds = encode(res)
            (stage/r["file"]).write_bytes(data)
        except Exception as e:
            fail(r,str(e))
            continue
        failures = 0
        emit("ok",block=r["block"],seconds=seconds)

rt = load_safe()
prepare_full_reference()
emit("ready")
def report_peak():
    if not cpu and hasattr(torch.cuda, "max_memory_allocated") and hasattr(torch.cuda,"max_memory_reserved"):
        emit("peak",allocated=torch.cuda.max_memory_allocated()/2**30,
             reserved=torch.cuda.max_memory_reserved()/2**30,size=size)
start = 0
while start<len(cfg["rows"]):
    if (stage/"stop").is_file(): break
    group = cfg["rows"][start:start+size]
    process_group(group)
    start += len(group)
    report_peak()
emit("end")
'''

def execute(rows, *, n=1, low=True, device="cuda", limit=0):
    if DONE:
        present = {p.name for p in CACHE.glob("*.ogg")}
        for key, p in list(DONE.items()):
            if p.name not in present:
                DONE.pop(key,None)
    missing = [r for r in rows if r["key"] not in DONE]
    todo = missing[:limit] if limit else missing
    print(f"選取 {len(rows):,} 段，已完成 {len(rows)-len(missing):,}，本次新增上限 {len(todo):,}。")
    if not todo:
        return
    stage = Path(tempfile.mkdtemp(dir=SESSION,prefix="batch-"))
    cfg = dict(backend=BACKEND,rows=todo,stage=str(stage),models=str(LOCAL/"models"),model=MODEL_ID,rev=MODEL_REV,codec=CODEC_ID,
               codec_rev=CODEC_REV,steps=STEPS,style=STYLE.strip(),scale=DURATION_SCALE,conditions=CONDITIONS,full_ref=FULL_REF,
               size=n,low=low,device=device,ff=FF)
    cfg_path = stage/"job.json"
    atomic(cfg_path,json.dumps(cfg,ensure_ascii=False).encode())
    from time import perf_counter
    wall_started = perf_counter()
    ready_at = None
    peak = None
    ended, failures, made = False,0,0
    log = ROOT/"logs"/(stage.name+".log")
    log.parent.mkdir(exist_ok=True)
    print("僅保存批次狀態與錯誤類別。")
    with log.open("w",encoding="utf-8") as out:
        proc = subprocess.Popen([str(PY),"-u","-c",WORKER,str(cfg_path)],cwd=REPO,env=ENV,
                                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
        try:
            for line in proc.stdout:
                if STOP.is_set(): (stage/"stop").touch()
                if not line.startswith("@@CV "):
                    continue
                event = json.loads(line[5:])
                kind = event["kind"]
                if kind in ("ready","ok","fail","end"):
                    print(kind, file=out, flush=True)
                if kind=="ready":
                    ready_at = perf_counter()
                    print("推論引擎就緒，開始配音。")
                elif kind=="peak":
                    peak = event
                elif kind=="note":
                    print(event["msg"])
                elif kind in ("ok","fail"):
                    r = JOBS[event["block"]]
                    if kind=="ok":
                        p = stage/r["file"]
                        remember(r,p.read_bytes())
                        p.unlink()
                        made += 1
                    else:
                        failures += 1
                        ERRORS[r["key"]] = error_kind(event["msg"])
                        print("失敗 #"+str(r["block"])+"　"+ERRORS[r["key"]])
                        atomic(CACHE.parent/"errors.json",json.dumps(ERRORS,ensure_ascii=False).encode())
                    print(f"[{made+failures}/{len(todo)}] 完成 {made} 段，失敗 {failures} 段，#{r['block']}")
                elif kind=="end":
                    ended = True
            code = proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdout.close()
            cfg_path.unlink(missing_ok=True)
            (stage/"full_reference.pt").unlink(missing_ok=True)
            now = perf_counter()
            if ready_at is not None and made:
                seconds=max(1e-6,now-ready_at)
                print(f"本次成功 {made} 段，失敗 {failures} 段。含模型載入共 {now-wall_started:.1f} 秒，載入後每分鐘 {made*60/seconds:.1f} 段。")
            if peak:
                print(f"每批設定 {n} 段，最後上限 {peak['size']} 段。PyTorch 峰值用量 {peak['allocated']:.2f} GiB，峰值保留 {peak['reserved']:.2f} GiB。")
            atomic(CACHE.parent/"errors.json",json.dumps(ERRORS,ensure_ascii=False).encode())
            print(f"已存 {len(DONE):,} ／ {len(ACTIVE):,} 段。下次用相同設定即可續跑。")
    if code or not ended:
        print("工作停止，請檢查模型下載、輸入檔或顯存。")
        raise RuntimeError(f"合成程序提前結束（{code}）。已保存的段落可用。若為 -9，請查看系統 RAM 使用量。")
    if failures:
        print("失敗段落會在下次選中時重試，詳情列在匯出報告。")



def is_reserved(name):
    return re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])",name.split('.')[0]) is not None

def save_plan():
    snapshot=dict(run=RUN_ID,script=sha(raw),voice=VOICE,model=CHOICE,steps=STEPS,scale=DURATION_SCALE,
                  seed=SEED,style="",edits={},retakes={},
                  source={},
                  jobs=[{k:r[k] for k in ('block','file','key','skip')} for r in JOBS.values()])
    atomic(ROOT/'latest.json',json.dumps(snapshot,ensure_ascii=False).encode())

def offline_export():
    global RUN_ID, CACHE, JOBS, ACTIVE, DONE, ERRORS, SOURCE, VOICE, CHOICE, STEPS
    global STYLE, DURATION_SCALE, SEED, RETAKES, TEXT_EDITS, SCRIPT_HASH
    path=ROOT/'latest.json'
    check(path.is_file(),"這個輸出資料夾還沒有進度。請先執行一次合成。")
    info=json.loads(path.read_text(encoding="utf-8"))
    RUN_ID, SCRIPT_HASH=info['run'],info['script']
    check(re.fullmatch('[a-f0-9]{16}',RUN_ID) and re.fullmatch('[a-f0-9]{64}',SCRIPT_HASH),"進度代號異常。")
    CACHE=ROOT/RUN_ID/'cache'
    SOURCE, VOICE, CHOICE, STEPS=info['source'],info['voice'],info['model'],info['steps']
    STYLE, DURATION_SCALE, SEED, RETAKES, TEXT_EDITS=(info[k] for k in ('style','scale','seed','retakes','edits'))
    JOBS={r['block']:r for r in info['jobs']}
    check(len(JOBS)==len(info['jobs']) and len(set(r['file'].lower() for r in JOBS.values()))==len(JOBS),"進度有重複項目。")
    for i,r in JOBS.items():
        check(type(i) is int and re.fullmatch(r'[A-Za-z0-9_-]{1,100}\.ogg',r['file']) and not is_reserved(r['file']) and
              re.fullmatch('[a-f0-9]{32}',r['key']),"進度檔名不合法。")
    ACTIVE=[r for r in JOBS.values() if not r['skip']]
    keys={r['key']:r for r in ACTIVE}
    DONE,ERRORS={},{}
    for p in CACHE.glob('*.ogg'):
        key=p.stem.split('_')[0]
        if key in keys and key not in DONE and re.fullmatch('[a-f0-9]{32}_[a-f0-9]{64}',p.stem):
            DONE[key]=p
            verified(keys[key])
    return export_zip()

def read_rows(path):
    if path:
        data=import_dialogue(local_file(path,"台詞清單"))
    else:
        examples=["おはようございます。","今日はいい天気ですね。","また明日、ここで会いましょう。"]
        data="".join(json.dumps(dict(block=n,file=f"demo_{n:03d}.ogg",text=t),ensure_ascii=False)+"\n"
                     for n,t in enumerate(examples,1)).encode()
    return data,load_script(data)

def run(args):
    global ROOT, PROJECT, EXPORTS, SESSION, BACKEND, raw, ROWS, SCRIPT_HASH
    BACKEND=args.device
    PROJECT="Amane_JP4_Story"
    ROOT=Path(args.output).expanduser().resolve()
    EXPORTS=ROOT/"exports"
    EXPORTS.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="session-",dir=ROOT) as tmp:
        SESSION=Path(tmp)
        if args.export_only:
            return offline_export()
        check(args.script or args.demo,"請選擇台詞檔，或勾選試跑 3 句。")
        check(not (args.script and args.demo),"請只選一種台詞來源。")
        raw,ROWS=read_rows(args.script)
        SCRIPT_HASH=sha(raw)
        print(f"已載入 {len(ROWS):,} 段。")
        check(2<=args.chunk<=30 and args.limit>=0,"分段秒數需為 2 至 30，本次上限不得小於零。")
        check(0.5<=args.scale<=2 and 0<=args.seed<2**31,"時長倍率或種子超出範圍。")
        local_file(args.voice,"參考音訊或聲線嵌入")
        if args.mode=='lora_reference':check(args.lora and Path(args.lora).exists(),"請選擇 LoRA ZIP 或資料夾。")
        if args.mode!='reference':check(args.model!='Small-MF',"嵌入及 LoRA 請使用 auto 或 Small-RF。")
        prepare_tools(BACKEND)
        if STOP.is_set(): raise InterruptedError("已停止。")
        conditions(args)
        make_plan(args)
        chosen=choose(args.ids)
        check(chosen,"沒有符合的可朗讀台詞。")
        save_plan()
        options=dict(low=args.low and BACKEND=='cuda',device='cpu' if BACKEND=='cpu' else args.codec)
        if args.preview:
            selected=chosen[:3]
            execute(selected,n=1,limit=0,**options)
            preview=ROOT/RUN_ID/"preview"
            for r in selected:
                data=verified(r)
                if data:atomic(preview/r["file"],data)
            check(preview.exists(),"試聽尚未成功。")
            print("試聽音檔已輸出至 preview。")
            return preview
        if not STOP.is_set():execute(chosen,n=args.batch,limit=args.limit,**options)
        pending=[r for r in chosen if r["key"] not in DONE and r["key"] in ERRORS]
        if pending and not args.limit and not STOP.is_set():
            print("重試未完成段落",len(pending))
            execute(pending,n=1,limit=0,**options)
        if STOP.is_set():raise InterruptedError("已暫停，下次按開始即可續跑。可用「匯出進度」另存現有音檔。")
        result=export_zip()
        if any(r["key"] not in DONE for r in ACTIVE):print("本次 ZIP 僅含已完成音檔。重新開始會跳過已完成的段落。")
        return result

def parser():
    p=argparse.ArgumentParser(description="CelesVoice 本機批次配音。無參數時開啟桌面介面。")
    p.add_argument("--script",default="",help="JSONL 或含 JP4 台詞的原始 ipynb")
    p.add_argument("--demo",action="store_true",help="使用三句原創日文示例")
    p.add_argument("--voice",default="",help="參考錄音或 speaker.safetensors")
    p.add_argument("--output",default=str(DEFAULT_OUT))
    p.add_argument("--mode",choices=["reference","speaker","lora_reference"],default="reference")
    p.add_argument("--lora",default="")
    p.add_argument("--model",choices=["auto","Small-MF","Small-RF"],default="auto")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--codec",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--low",action="store_true")
    p.add_argument("--batch",type=int,default=2,choices=[1,2,4,8,16])
    p.add_argument("--chunk",type=int,default=15)
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--scale",type=float,default=1.)
    p.add_argument("--style",default="")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--ids",default="",help="例如 1,3,7-12")
    p.add_argument("--edits",default="",help="含 text_edits 或 retakes 字典的 JSON")
    p.add_argument("--restore",default="",help="從相同設定的進度 ZIP 還原")
    p.add_argument("--preview",action="store_true")
    p.add_argument("--export-only",action="store_true",help="只匯出上次進度，不需模型或錄音")
    return p


def gui():
    import queue
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from tkinter.scrolledtext import ScrolledText
    win=tk.Tk()
    win.title("CelesVoice  •  FullRef 本機配音")
    win.minsize(720,570)
    win.geometry("860x700")
    box=ttk.Frame(win,padding=(20,14))
    box.pack(fill='both',expand=True)
    box.columnconfigure(1,weight=1)
    box.rowconfigure(10,weight=1)
    ttk.Label(box,text="CelesVoice   /   本機批次配音",font=("Microsoft JhengHei UI",16,"bold")).grid(row=0,column=0,columnspan=3,sticky="w")
    ttk.Label(box,text="Irodori-TTS v5    ·    完整參考錄音    ·    本機續跑    ·    Ogg Vorbis").grid(row=1,column=0,columnspan=3,sticky="w",pady=(2,12))
    fields={}
    def entry(row,label,key,types,default=""):
        var=fields[key]=tk.StringVar(value=default)
        ttk.Label(box,text=label).grid(row=row,column=0,sticky="w",pady=4,padx=(0,12))
        ttk.Entry(box,textvariable=var).grid(row=row,column=1,sticky="ew")
        def browse():
            if types is None: name=filedialog.askdirectory(parent=win)
            else:name=filedialog.askopenfilename(parent=win,filetypes=[("支援的檔案",types),("所有檔案","*.*")])
            if name:var.set(name)
            if name and key=="script":demo.set(False)
        ttk.Button(box,text="選擇…",command=browse).grid(row=row,column=2,padx=(8,0))
    demo=tk.BooleanVar()
    entry(2,"台詞清單","script","*.jsonl *.ipynb")
    entry(3,"參考音訊 / 聲線","voice","*.wav *.mp3 *.flac *.m4a *.ogg *.safetensors")
    entry(4,"輸出與進度","output",None,str(DEFAULT_OUT))
    entry(5,"匯入進度（選填）","restore","*.zip")
    settings=ttk.Frame(box)
    settings.grid(row=6,column=0,columnspan=3,sticky="ew",pady=(8,2))
    for i,(key,label,choices) in enumerate([
        ("device","推論裝置",("cuda","cpu")),("model","模型",("auto","Small-MF","Small-RF")),
        ("batch","每批段數",("2","1","4","8","16")),("chunk","分段秒數",("15","5","10","20","30")),
        ("codec","編解碼",("cuda","cpu"))]):
        settings.columnconfigure(i,weight=1)
        ttk.Label(settings,text=label).grid(row=0,column=i,sticky="w")
        fields[key]=tk.StringVar(value=choices[0])
        ttk.Combobox(settings,values=choices,state="readonly",width=11,textvariable=fields[key]).grid(row=1,column=i,sticky="ew",padx=(0,8))
    more=ttk.Frame(box)
    more.grid(row=7,column=0,columnspan=3,sticky="ew",pady=7)
    low=tk.BooleanVar()
    ttk.Checkbutton(more,text="三句示例",variable=demo).pack(side='left',padx=(0,12))
    ttk.Checkbutton(more,text="低顯存",variable=low).pack(side='left',padx=(0,12))
    for key,label,default,width in [('limit','新增上限（0 全部）','0',6),('ids','指定段號','',17)]:
        ttk.Label(more,text=label).pack(side='left')
        fields[key]=tk.StringVar(value=default)
        ttk.Entry(more,textvariable=fields[key],width=width).pack(side='left',padx=(4,12))
    controls=ttk.Frame(box)
    controls.grid(row=8,column=0,columnspan=3,sticky="ew",pady=(0,7))
    status=tk.StringVar(value="首次合成需要連網下載環境和模型。請選擇你有權使用的文字與錄音。")
    ttk.Label(box,textvariable=status,wraplength=680).grid(row=9,column=0,columnspan=3,sticky="w",pady=(0,6))
    log=ScrolledText(box,height=10,wrap="word",background="#122139",foreground="#e9f2ff",font=("Microsoft JhengHei UI",10),state="disabled",padx=10,pady=6)
    log.grid(row=10,column=0,columnspan=3,sticky="nsew")
    events=queue.Queue()
    busy=False
    latest=None
    class Sink:
        def write(self,s):
            if s:events.put(('log',s))
            return len(s)
        def flush(self):pass
    def job(args):
        try:
            with contextlib.redirect_stdout(Sink()):
                artifact=run(args)
            events.put(('done',artifact))
        except InterruptedError as exc:events.put(('pause',str(exc)))
        except Exception as exc:
            events.put(('log',type(exc).__name__+'\n'))
            events.put(('error',str(exc)))
    def start(action):
        nonlocal busy
        if busy:return
        args=parser().parse_args([])
        for k,v in fields.items(): setattr(args,k,v.get().strip().strip('"'))
        if not args.output: return messagebox.showwarning("輸出位置","請選擇本機資料夾。")
        args.preview=action=='preview'
        args.export_only=action=='export'
        args.demo=demo.get()
        if args.demo:args.script=""
        args.low=low.get()
        if args.voice.lower().endswith('.speaker.safetensors'):args.mode="speaker"
        if not args.export_only:
            if not args.limit.isdecimal():return messagebox.showerror("設定","新增上限需為 0 或正整數。")
            args.limit=int(args.limit)
            args.chunk=int(args.chunk)
            args.batch=int(args.batch)
        STOP.clear()
        busy=True
        for btn in start_buttons:btn.config(state='disabled')
        stopbtn.config(state='normal')
        status.set("執行中。環境安裝及模型下載可能需要幾分鐘，詳細訊息亦會顯示在啟動視窗。")
        threading.Thread(target=job,args=(args,),daemon=False).start()
    def stop():
        STOP.set()
        status.set("等待目前的安裝步驟或批次結束，請保留視窗。")
        stopbtn.config(state='disabled')
    def show_output():
        location=latest or Path(fields['output'].get())
        if location.exists():os.startfile(str(location))
    def pump():
        nonlocal busy,latest
        for _ in range(120):
            try:kind,x=events.get_nowait()
            except queue.Empty:break
            if kind!='log':
                busy=False
                stopbtn.config(state='disabled')
                for btn in start_buttons:btn.config(state='normal')
                if kind=='done':
                    latest=x if x.is_dir() else x.parent
                    x="已輸出至 "+str(x)
                elif kind=='error':x="執行失敗。"+x
                status.set(x[:160])
                x+='\n'
            log.config(state='normal')
            log.insert('end',x)
            if int(log.index('end-1c').split('.')[0])>500:log.delete('1.0','101.0')
            log.see('end')
            log.config(state='disabled')
        win.after(90,pump)
    start_buttons=[]
    for title,act in [('試聽前三段','preview'),('開始 / 續跑','start'),('匯出上次進度','export')]:
        btn=ttk.Button(controls,text=title,command=lambda act=act:start(act))
        btn.pack(side='left',padx=(0,7))
        start_buttons.append(btn)
    stopbtn=ttk.Button(controls,text="暫停",command=stop,state='disabled')
    stopbtn.pack(side='left')
    ttk.Button(controls,text="開啟輸出資料夾",command=show_output).pack(side='right')
    def close():
        if busy:stop()
        else:win.destroy()
    win.protocol("WM_DELETE_WINDOW",close)
    pump()
    win.mainloop()

if __name__=="__main__":
    if len(sys.argv)==1:gui()
    else:
        try:run(parser().parse_args())
        except (ValueError, OSError, subprocess.CalledProcessError, RuntimeError, zipfile.BadZipFile) as exc:
            sys.exit("執行失敗。"+str(exc))
