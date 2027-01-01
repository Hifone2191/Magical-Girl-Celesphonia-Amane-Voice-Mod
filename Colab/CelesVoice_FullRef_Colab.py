# -*- coding: utf-8 -*-
"""CelesVoice FullRef | Irodori-TTS v5 | Google Colab GPU
在自己的 Colab GPU 工作階段執行 %run /content/CelesVoice_FullRef_Colab.py
輸入清單用 UTF-8 JSONL，每行含 block、file、text。只使用有權使用的素材。
預設不掛載 Drive。若需備份，在開始前將 USE_DRIVE 改為 True。未備份請於離線前下載 ZIP。
此程式在雲端處理使用者提供的檔案。公開時請使用未填入資料的原始副本。
"""

# %% 1　載入清單與檢查 Colab GPU
if __name__ == "__main__":
    #@title 1　載入清單與檢查 Colab GPU
    USE_DRIVE = False #@param {type:"boolean"}
    PROJECT = "Amane_JP4_Story" #@param {type:"string"}
    SCRIPT = "upload" #@param ["upload", "demo"]
    SCRIPT_PATH = "" #@param {type:"string"}
    import os, sys, re, io, json, hashlib, zipfile, gzip, base64, subprocess, shutil
    import tempfile, uuid, wave, datetime, contextlib
    from pathlib import Path, PurePosixPath
    import numpy as np
    from IPython.display import display, Audio
    from google.colab import files
    from tqdm.auto import tqdm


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

    def fetch_file(label, path=""):
        if path.strip():
            f = Path(path.strip()).expanduser().resolve()
        else:
            print(label, "｜請選擇一個檔案")
            # 限定在新資料夾接收，避免重複上傳後誤用舊檔。
            with contextlib.chdir(tempfile.mkdtemp(dir=SESSION, prefix="in-")):
                got = files.upload()
                check(len(got)==1, "請只上傳一個檔案。")
                f = Path(next(iter(got))).resolve()
        check(f.is_file() and f.stat().st_size>0, "無法讀取選取的檔案。")
        return f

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
            check(not re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])",name.split(".")[0]),f"第 {n} 行是 Windows 保留檔名。")
            ids.add(i); names.add(name.lower())
            data.append(dict(block=i, text=text, file=name))
        check(data, "清單沒有台詞。")
        return sorted(data, key=lambda r:r["block"])

    def sayable(s):
        return any(ch.isalnum() for ch in s)

    if globals().get("_jp4_timer") is not None:
        _jp4_timer.cancel()
    VOICE_READY = PLAN_READY = ENV_READY = ENGINE_READY = False
    check(re.fullmatch(r'[\w-]{1,48}', PROJECT), "專案名稱只能用文字、數字、底線及連字號。")
    check(shutil.which("nvidia-smi"), "請先將 Colab 執行階段設成 T4 或其他 NVIDIA GPU，再執行本格。")
    print("已找到 NVIDIA GPU 工具。")
    FF = shutil.which("ffmpeg")
    check(FF and "libvorbis" in subprocess.check_output([FF,"-hide_banner","-encoders"],text=True,env=child_env()), "找不到支援 libvorbis 的 FFmpeg，請改用標準 Colab GPU 執行階段。")
    LOCAL = Path("/content/celesvoice_v5")
    LOCAL.mkdir(parents=True,exist_ok=True)
    SESSION = Path(tempfile.mkdtemp(dir=LOCAL,prefix="session-"))
    ROOT = LOCAL / "projects" / PROJECT
    if USE_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")
        check(os.path.ismount("/content/drive") and Path("/content/drive/MyDrive").is_dir(), "Drive 掛載未完成，請重新執行第 1 步。")
        ROOT = Path("/content/drive/MyDrive/CelesVoice") / PROJECT
    ROOT.mkdir(parents=True,exist_ok=True)
    # 僅解析資料，不執行上傳的筆記本。
    def import_dialogue(p):
        kind=p.suffix.lower()
        check(kind in (".jsonl",".ipynb"), "請上傳 JSONL 或原版 JP4 FullRef Notebook。")
        check(p.stat().st_size <= 32*1024**2, "上傳檔案超過 32 MiB。請改用純文字 JSONL。")
        if kind == ".jsonl":
            return p.read_bytes()
        book=json.loads(p.read_text(encoding="utf-8-sig"))
        pattern=r'raw\s*=\s*gzip\.decompress\(base64\.b64decode\("""([a-zA-Z0-9+/=\s]+)"""\)\)'
        blobs=[]
        for c in book.get("cells",[]):
            if c.get("cell_type")=="code":
                blobs.extend(re.findall(pattern,"".join(c.get("source",[]))))
        check(len(blobs)==1,"未找到唯一的 JP4 內嵌清單。請提供原版 FullRef 或 JSONL，勿選此公開版。")
        compressed=base64.b64decode("".join(blobs[0].split()),validate=True)
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as f:
            data=f.read(8*1024**2+1)
        check(sha(data)==JP4_HASH,"內建清單不符合原版 JP4。自訂文字請使用 JSONL。")
        return data

    JP4_HASH="c72eb4a995bdf407a66cf9584153a4da613216a354b7090b05e0310ffe3232f6"
    if SCRIPT=="demo":
        examples=["おはようございます。","今日はいい天気ですね。","また明日、ここで会いましょう。"]
        raw="".join(json.dumps(dict(block=n,file=f"demo_{n:03d}.ogg",text=t),ensure_ascii=False)+"\n" for n,t in enumerate(examples,1)).encode("utf-8")
    else:
        raw=import_dialogue(fetch_file("台詞清單（JSONL）或內含 3,809 段清單的原版 FullRef",SCRIPT_PATH))
    ROWS = load_script(raw)
    IS_JP4 = sha(raw)==JP4_HASH
    if IS_JP4:
        check(len(ROWS)==3809 and all(sayable(q["text"]) for q in ROWS),"JP4 清單數量或文字有異常。")
    print("JP4 原版" if IS_JP4 else "自訂或範例",f"已載入 {len(ROWS):,} 段。")
    print("已設定進度目錄。")
    if not USE_DRIVE:
        print("未啟用 Drive。執行階段回收會清除進度，請及時下載第 7 步的 ZIP。")

# %% 2　完整參考錄音與分段設定
if __name__ == "__main__":
    #@title 2　完整參考錄音與分段設定
    VOICE = "reference" #@param ["reference", "speaker", "lora_reference"]
    VOICE_PATH = "" #@param {type:"string"}
    CHUNK_SECONDS = 15 #@param [5, 10, 15, 20, 30] {type:"raw"}
    SHOW_REFERENCE = False #@param {type:"boolean"}
    FULL_REF = None
    LORA_PATH = "" #@param {type:"string"}
    VOICE_READY = PLAN_READY = False
    check(VOICE in ("reference","speaker","lora_reference"),"請從選單指定聲線類型。")
    ASSETS = Path(tempfile.mkdtemp(dir=SESSION, prefix="voice-"))
    CONDITIONS, SOURCE = {}, {"mode":VOICE}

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

    if VOICE=="speaker":
        src = fetch_file("Speaker Inversion 聲線",VOICE_PATH)
        check(src.name.endswith(".speaker.safetensors"), "請選取以 .speaker.safetensors 結尾的聲線嵌入檔。")
        embed = ASSETS / "voice.speaker.safetensors"
        shutil.copyfile(src, embed)
        SOURCE["embedding"] = sha(embed.read_bytes())
        CONDITIONS["ref_embed"] = str(embed)
        print("已載入聲線嵌入。")
    else:
        check(isinstance(CHUNK_SECONDS,int) and 2<=CHUNK_SECONDS<=30,"每段請填 2 到 30 秒。")
        src = fetch_file("完整單人參考錄音", VOICE_PATH)
        ref = ASSETS/"full-reference.wav"
        # 只轉換音軌格式，不裁切、去靜音或抽樣。
        subprocess.run([FF,"-nostdin","-hide_banner","-loglevel","error","-xerror","-y","-i",str(src),
                        "-map","0:a:0","-ar","48000","-ac","1","-c:a","pcm_s16le",str(ref)],check=True,env=child_env())
        def inspect_pcm(reader, chunk_sec):
            rate=reader.getframerate()
            frames=reader.getnframes()
            check((rate,reader.getnchannels(),reader.getsampwidth())==(48000,1,2),"需為 48 kHz 單聲道 PCM。")
            check(frames>=rate,"參考錄音至少需一秒。")
            limit=rate*chunk_sec
            count=(frames+limit-1)//limit
            # 均分樣本，避免最後一段只有幾毫秒。
            lengths=[(i+1)*frames//count-i*frames//count for i in range(count)]
            h=hashlib.sha256()
            peak=0
            for n in lengths:
                pcm=reader.readframes(n)
                check(len(pcm)==2*n,"音訊未讀完整，請重新上傳。")
                h.update(pcm)
                buf=np.frombuffer(pcm,dtype="<i2")
                peak=max(peak,int(buf.max()),-int(buf.min()))
            check(peak>50,"整份錄音接近靜音。")
            check(reader.tell()==sum(lengths)==frames and max(lengths)<=limit,"分段覆蓋異常。")
            return dict(pcm=h.hexdigest(),samples=frames,rate=rate,lengths=lengths,peak=peak)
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
        if SHOW_REFERENCE:
            with wave.open(str(ref),"rb") as reader:
                snippet=reader.readframes(min(info["rate"]*8,info["samples"]))
            print("以下僅預覽開頭最多 8 秒。合成仍使用完整音訊。")
            display(Audio(np.frombuffer(snippet,dtype="<i2").astype("float32")/32768.,rate=48000,normalize=False))
        if VOICE=="lora_reference":
            a = Path(LORA_PATH.strip()).expanduser() if LORA_PATH.strip() else fetch_file("LoRA adapter ZIP")
            SOURCE["lora"] = copy_adapter(a,ASSETS/"adapter")
            CONDITIONS["lora_adapter"] = str(ASSETS/"adapter")
            print("已讀取 LoRA adapter。")
    VOICE_READY = True

# %% 3　合成設定與進度檢查
if __name__ == "__main__":
    #@title 3　合成設定與進度檢查
    MODEL = "auto" #@param ["auto", "Small-MF", "Small-RF"]
    STYLE = "" #@param {type:"string"}
    DURATION_SCALE = 1.0 #@param {type:"number"}
    SEED = 1234 #@param {type:"integer"}
    SKIP_PUNCTUATION = True #@param {type:"boolean"}
    RESTORE_ZIP = False #@param {type:"boolean"}
    TEXT_EDITS = {}  # 例如 {2887: "テスト"}，填入該框完整的新台詞。
    RETAKES = {}     # 例如 {2887: 1, 2890: 2}，只重錄第 2887、2890 段。保留此設定才能繼續使用新版。
    PLAN_READY = False
    check(VOICE_READY, "請先提供第 2 步的聲線。")
    check(0.5<=DURATION_SCALE<=2 and 0<=SEED<2**31,"請使用 0.5–2.0 倍時長和非負的 31 位元種子。")
    check(MODEL in ("auto","Small-MF","Small-RF"),"請選擇模型。")
    CHOICE = ("Small-MF" if VOICE=="reference" else "Small-RF") if MODEL=="auto" else MODEL
    check(CHOICE=="Small-RF" or VOICE=="reference","既有的 RF 訓練成果請搭配 Small-RF 或 auto。")
    GIT_REV = "ee0d11b343646317a147f5ffc7afc01452ed309b"
    VERSIONS = {
        "Small-MF": ("Aratako/Irodori-TTS-v5-Small-MF","c11b228953b63bd2d6eaaa214045988ed954c42e",4),
        "Small-RF": ("Aratako/Irodori-TTS-v5-Small","041d283300abd513046421c706165700e0b2c1dd",40)
    }
    MODEL_ID, MODEL_REV, STEPS = VERSIONS[CHOICE]
    CODEC_ID, CODEC_REV = "Aratako/Semantic-DACVAE-Japanese-32dim","2ad9673b0a5e8c81a387e50fe5a83b5d9af97444"
    PROFILE = dict(format=1, code=GIT_REV, model=MODEL_REV, codec=CODEC_REV, voice=SOURCE, style=STYLE.strip(),
                   steps=STEPS, seed=int(SEED), scale=float(DURATION_SCALE), output="vorbis-q5")
    RUN_ID = freeze(PROFILE)[:16]
    CACHE = ROOT / RUN_ID / "cache"
    CACHE.mkdir(parents=True,exist_ok=True)
    ALL_IDS = {r["block"] for r in ROWS}
    check((set(TEXT_EDITS)|set(RETAKES))<=ALL_IDS, "修改清單含有不存在的台詞段號。")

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

    JOBS = {r["block"]:prepare(r) for r in ROWS}
    ACTIVE = [r for r in JOBS.values() if not r["skip"]]
    check(ACTIVE,"沒有可朗讀的台詞，請檢查清單。")
    # 進度檔名同時記錄請求與音訊指紋。匯出時才換回遊戲的精確檔名。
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
            check("CelesVoice/progress.json" in z.namelist(), "請選擇第 7 步產生的進度 ZIP。")
            prev = json.loads(zip_member(z, "CelesVoice/progress.json", 16*1024**2))
            check(prev.get("script")=="JP4-Story-"+sha(raw),"這份進度 ZIP 與當前台詞清單不符，請選擇同一份清單產生的 ZIP。")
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

    DONE, ERRORS = {}, {}
    if (CACHE.parent/"errors.json").is_file():
        ERRORS = {k:"前次合成失敗" for k in json.loads((CACHE.parent/"errors.json").read_text(encoding="utf-8")) if re.fullmatch("[a-f0-9]{32}",k)}
    keys = {r["key"]:r for r in ACTIVE}
    existing = list(CACHE.glob("*.ogg"))
    for p in tqdm(existing,desc="核對已完成音檔",disable=not existing):
        key = p.stem.split("_")[0]
        if key in keys and key not in DONE and re.fullmatch("[a-f0-9]{32}_[a-f0-9]{64}",p.stem):
            DONE[key] = p
            if verified(keys[key]) is not None:
                ERRORS.pop(key,None)
    if RESTORE_ZIP:
        restore(fetch_file("本 Notebook 匯出的 CelesVoice ZIP"))
    PLAN_READY = True
    print(f"{CHOICE} · {STEPS} 步")
    print(f"已完成 {len(DONE):,} ／ {len(ACTIVE):,}　待生成 {len(ACTIVE)-len(DONE):,}　略過純標點 {len(ROWS)-len(ACTIVE)}")
    print("進度已在專案內建立。")

# %% 4　準備 Irodori-TTS 與檢查 CUDA
if __name__ == "__main__":
    #@title 4　準備 Irodori-TTS 與檢查 CUDA
    check(PLAN_READY, "請先完成第 3 步。")
    ENV_READY = ENGINE_READY = False
    REPO = LOCAL / ("Irodori-" + GIT_REV[:12])
    REPO.mkdir(exist_ok=True)
    ENV = child_env()
    for key in ("VIRTUAL_ENV","PYTHONPATH","PYTHONHOME","UV_PROJECT_ENVIRONMENT","PYTORCH_CUDA_ALLOC_CONF","PYTORCH_ALLOC_CONF","UV_PYTHON"):
        ENV.pop(key,None)
    ENV.update(OMP_NUM_THREADS="2",MALLOC_ARENA_MAX="2",PYTHONUNBUFFERED="1",PYTORCH_ALLOC_CONF="expandable_segments:True",
               HF_HUB_DISABLE_TELEMETRY="1",HF_HUB_DISABLE_PROGRESS_BARS="1",HF_HUB_DOWNLOAD_TIMEOUT="240",
               TOKENIZERS_PARALLELISM="false",UV_HTTP_TIMEOUT="300")
    def command(args, cwd=REPO, capture=False):
        return subprocess.run(list(map(str,args)),cwd=cwd,env=ENV,check=True,text=True,
                              stdout=subprocess.PIPE if capture else None).stdout

    remote = "https://github.com/Aratako/Irodori-TTS.git"
    if not (REPO/".git").is_dir():
        command(["git","init","-q"])
    if not (REPO/"uv.lock").is_file():
        command(["git","fetch","-q","--depth=1",remote,GIT_REV])
        command(["git","checkout","--detach","-q","FETCH_HEAD"])
    check(command(["git","rev-parse","HEAD"],capture=True).strip()==GIT_REV, "原始碼版本不符。請在全新的 Colab 執行階段重試。")
    print("已核對原始碼版本。")
    command([sys.executable,"-m","pip","install","-q","uv==0.14.0"])
    command([sys.executable,"-m","uv","sync","--python","3.12","--extra","cu128","--frozen","--no-progress"])
    PY = REPO/".venv/bin/python"
    command([PY,"-c",r"""
import torch, soundfile
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
import inspect
params=inspect.signature(SamplingRequest).parameters
if not {"ref_latent","max_ref_seconds"}<=set(params):
    raise RuntimeError("此版本不支援完整參考特徵輸入，停止以避免截斷。")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA 無法使用，請切換至 Colab GPU 執行階段。")
a = torch.ones((16,16),device="cuda",dtype=torch.float16)
assert (a@a)[0,0].item()==16
print("CUDA 測試通過。")
"""])
    ENV_READY = True
    print("環境已就緒。請繼續執行 4.1 和第 5 步。")

# %% 4.1　建立批次合成與個別重試工具
if __name__ == "__main__":
    #@title 4.1　建立批次合成與個別重試工具
    check(ENV_READY, "請先執行第 4 步。")
    ENGINE_READY = False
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
    return hf_hub_download(repo_id=repo, token=False, revision=rev, filename=name, local_dir=str(Path(cfg["models"])/rev))

emit("note", msg="檢查模型、tokenizer 和 DACVAE。第一次需要下載，之後會沿用快取。")
checkpoint = get(cfg["model"], cfg["rev"], "model.safetensors")
for name in ("tokenizer/tokenizer.json","tokenizer/tokenizer_config.json"):
    get(cfg["model"],cfg["rev"],name)
codec = get(cfg["codec"],cfg["codec_rev"],"weights.pth")
prec = "bf16" if torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported() else "fp16"
rt = None
low, device, size = cfg["low"], cfg["device"], cfg["size"]
failures = 0

def load():
    emit("note",msg=f"載入模型 {prec} ｜codec {device} ｜低顯存 {low} ｜每批 {size} 段")
    return InferenceRuntime.from_key(RuntimeKey(
        checkpoint=str(checkpoint), codec_repo=str(codec), model_device="cuda", model_precision=prec,
        codec_device=device, codec_precision="fp32", low_vram=low, pin_memory=False,
        model_fp16_accum=False, attention_precision="fp16"))

def oom(e):
    s = str(e).lower()
    return isinstance(e,torch.cuda.OutOfMemoryError) or ("out of memory" in s and "cuda" in s)

def cleanup():
    gc.collect()
    torch.cuda.empty_cache()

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
            raise RuntimeError("參考 WAV 與第 2 步不一致，請重跑第 2、3 步。")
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
        raise ValueError(proc.stderr.decode(errors="replace")[-500:])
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
    if hasattr(torch.cuda, "max_memory_allocated") and hasattr(torch.cuda,"max_memory_reserved"):
        emit("peak",allocated=torch.cuda.max_memory_allocated()/2**30,
             reserved=torch.cuda.max_memory_reserved()/2**30,size=size)
start = 0
while start<len(cfg["rows"]):
    group = cfg["rows"][start:start+size]
    process_group(group)
    start += len(group)
    report_peak()
emit("end")
'''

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

    def execute(rows, *, n=1, low=True, device="cuda", limit=0):
        check(PLAN_READY and ENGINE_READY,"請依序完成第 1 到 4.1 步。")
        check(n in (1,2,4,8,16), f"BATCH_SIZE 目前為 {n}，請選 1、2、4、8 或 16。")
        check(device in ("cuda","cpu"), f"CODEC_DEVICE 目前為 {device!r}，請在第 5 步選 cuda 或 cpu 並重新執行該格。")
        check(type(limit) is int and limit>=0, f"MAX_NEW 目前為 {limit!r}，請填 0 或正整數。")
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
        cfg = dict(rows=todo,stage=str(stage),models=str(LOCAL/"models"),model=MODEL_ID,rev=MODEL_REV,codec=CODEC_ID,
                   codec_rev=CODEC_REV,steps=STEPS,style=STYLE.strip(),scale=DURATION_SCALE,conditions=CONDITIONS,full_ref=FULL_REF,
                   size=n,low=low,device=device,ff=FF)
        cfg_path = stage/"job.json"
        atomic(cfg_path,json.dumps(cfg,ensure_ascii=False).encode())
        from time import perf_counter
        wall_started = perf_counter()
        ready_at = None
        peak = None
        ended, failures, made = False,0,0
        log = stage/"worker.log"
        print("僅保存批次狀態與錯誤類別。")
        with log.open("w",encoding="utf-8") as out, tqdm(total=len(todo),unit="段",desc="合成與檢查") as bar:
            proc = subprocess.Popen([str(PY),"-u","-c",WORKER,str(cfg_path)],cwd=REPO,env=ENV,
                                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            try:
                for line in proc.stdout:
                    if not line.startswith("@@CV "):
                        continue
                    event = json.loads(line[5:])
                    kind = event["kind"]
                    if kind in ("ready","ok","fail","end"):
                        print(kind, file=out, flush=True)
                    if kind=="ready":
                        ready_at = perf_counter()
                    elif kind=="peak":
                        peak = event
                        bar.set_postfix_str(f"完成 {made} ｜失敗 {failures} ｜每批 {peak['size']} ｜峰值 {peak['allocated']:.1f} GiB",refresh=False)
                    elif kind=="note":
                        tqdm.write(event["msg"])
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
                            tqdm.write("失敗 #"+str(r["block"])+"　"+ERRORS[r["key"]])
                            atomic(CACHE.parent/"errors.json",json.dumps(ERRORS,ensure_ascii=False).encode())
                        bar.set_postfix_str(f"完成 {made} ｜失敗 {failures} ｜#{r['block']}",refresh=False)
                        bar.update()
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
                print(f"已存 {len(DONE):,} ／ {len(ACTIVE):,} 段。可在第 7 步匯出，或重跑以接續。")
        if code or not ended:
            print("工作停止，請檢查模型下載、輸入檔或顯存。")
            raise RuntimeError(f"合成程序提前結束（{code}）。已保存的段落可用。若為 -9，請查看系統 RAM 使用量。")
        if failures:
            print("失敗段落會在下次選中時重試，詳情列在匯出報告。")

    def listen(r):
        data = verified(r)
        if data is None:
            print("尚未完成",r["block"])
            return
        pcm = subprocess.run([FF,"-loglevel","error","-i","pipe:0","-ac","1","-ar","48000","-f","s16le","pipe:1"],
                             input=data,capture_output=True,check=True,env=child_env()).stdout
        y = np.frombuffer(pcm,dtype="<i2").astype("float32") / 32768.
        print(f"試聽第 {r['block']} 段")
        display(Audio(np.clip(y,-1,1),rate=48000,normalize=False))

    ENGINE_READY = True
    print("批次工具已就緒。")

# %% 5　試聽配音並核對事件檔名
if __name__ == "__main__":
    #@title 5　試聽配音並核對事件檔名
    PREVIEW_IDS = "" #@param {type:"string"}
    LOW_VRAM = False #@param {type:"boolean"}
    CODEC_DEVICE = "cuda" #@param ["cuda","cpu"]
    PREVIEW = False #@param {type:"boolean"}
    if PREVIEW:
        sample = choose(PREVIEW_IDS) if PREVIEW_IDS.strip() else ACTIVE[:3]
        check(1<=len(sample)<=10,"請選取 1 到 10 段可朗讀的台詞。")
        execute(sample,low=LOW_VRAM,device=CODEC_DEVICE)
        for r in sample:
            listen(r)
        check(all(r["key"] in DONE for r in sample),"試聽未全部成功，請查看失敗訊息後再正式合成。")
        print("試聽完成。如需調整聲線，重跑第 2、3、5 步。只改台詞或風格時重跑第 3、5 步即可。")
    else:
        print("已跳過試聽。下一步將依第 6 步的設定繼續。")

# %% 6　合成所有尚未完成的劇情台詞
if __name__ == "__main__":
    #@title 6　合成所有尚未完成的劇情台詞
    RUN_BATCH = True #@param {type:"boolean"}
    SCOPE = "全部劇情" #@param ["全部劇情", "只配回想", "只修訂舊句", "其他劇情"]
    BATCH_SIZE = 2 #@param [1, 2, 4, 8, 16] {type:"raw"}
    MAX_NEW = 0 #@param {type:"integer"}
    ONLY_IDS = "" #@param {type:"string"}
    if RUN_BATCH:
        ranges = {"全部劇情":"2887-6695", "只配回想":"2892,2893,2930-6400",
                  "只修訂舊句":"2887-2929", "其他劇情":"6401-6695"}
        check(IS_JP4 or ONLY_IDS.strip() or SCOPE=="全部劇情", "自訂清單及示例請使用全部劇情或填入 ONLY_IDS。")
        selected = choose(ONLY_IDS.strip() or (ranges[SCOPE] if SCOPE!="全部劇情" else ""))
        check(selected, "沒有選到可合成的段號。")
        opts = dict(low=globals().get("LOW_VRAM",False),device=globals().get("CODEC_DEVICE","cuda"))
        execute(selected,n=int(BATCH_SIZE),limit=MAX_NEW,**opts)
        pending = [r for r in selected if r["key"] not in DONE and r["key"] in ERRORS]
        if pending and not MAX_NEW:
            print(f"逐段重試 {len(pending)} 個失敗項目。")
            execute(pending,n=1,limit=0,**opts)
        missing = sum(r["key"] not in DONE for r in selected)
        print(f"本次範圍已完成 {len(selected)-missing:,} ／ {len(selected):,} 段。")
    else:
        print("已暫停正式合成。需要時勾選 RUN_BATCH 後執行本格。")

# %% 7　匯出配音 ZIP 與缺漏報告
if __name__ == "__main__":
    #@title 7　匯出配音 ZIP 與缺漏報告
    DOWNLOAD = True #@param {type:"boolean"}
    AUTO_DISCONNECT = True #@param {type:"boolean"}
    import threading
    if globals().get("_jp4_timer") is not None:
        _jp4_timer.cancel()
    _jp4_timer = None
    def export_zip():
        check(PLAN_READY,"請先建立第 3 步的清單。")
        check(DONE, "尚未有音檔。請先試聽或匯入進度。")
        completed, report = {}, ["段號\t狀態\t音檔\t說明"]
        target = SESSION / ("pack-"+uuid.uuid4().hex+".tmp")
        with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
            for i, r in tqdm(JOBS.items(),total=len(JOBS),desc="驗證與打包"):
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
            check(completed,"沒有通過驗證的音檔。請再執行第 6 步。")
            meta = dict(script="JP4-Story-"+sha(raw),run=RUN_ID,model=CHOICE,steps=STEPS,completed=completed)
            z.writestr("CelesVoice/progress.json",json.dumps(meta,ensure_ascii=False,indent=2).encode("utf8"),compress_type=zipfile.ZIP_DEFLATED)
            z.writestr("CelesVoice/report.tsv",("\r\n".join(report)+"\r\n").encode("utf-8-sig"),compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(target) as z:
            check(z.testzip() is None and len(z.namelist())==len(completed)+2,"ZIP 驗證失敗。")
        tag = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
        path = SESSION/f"CelesVoice_{PROJECT}_{len(completed):04d}_{tag}_{uuid.uuid4().hex[:4]}.zip"
        target.replace(path)
        print(f"已打包 {len(completed):,} 段，剩餘 {len(ACTIVE)-len(completed):,} 段，另有 {len(ROWS)-len(ACTIVE)} 段純標點。")
        print(f"已建立 ZIP（{path.stat().st_size/2**20:.1f} MiB）")
        if USE_DRIVE:
            check(os.path.ismount("/content/drive") and ROOT==Path("/content/drive/MyDrive/CelesVoice")/PROJECT, "Drive 掛載異常，保留執行階段。")
            dst = ROOT/"exports"/path.name
            dst.parent.mkdir(parents=True,exist_ok=True)
            temp = dst.with_suffix(".partial")
            shutil.copyfile(path,temp)
            check(temp.stat().st_size==path.stat().st_size,"Drive 複製不完整，請先下載本機 ZIP。")
            temp.replace(dst)
            print("已儲存至專案的 exports 目錄。")
        return path

    def file_sha(path):
        h=hashlib.sha256()
        with path.open("rb") as stream:
            for part in iter(lambda:stream.read(2**20),b""):
                h.update(part)
        return h.hexdigest()

    def verify_drive_zip(local, remote):
        check(remote.is_file() and remote.stat().st_size==local.stat().st_size, "Drive ZIP 尚未完整同步。")
        digest=file_sha(local)
        check(file_sha(remote)==digest,"Drive ZIP 與本機校驗碼不符，保留執行階段。")
        expected={r["file"]:r["key"] for r in JOBS.values()}
        with zipfile.ZipFile(remote) as z:
            meta=json.loads(z.read("CelesVoice/progress.json"))
            check(meta["script"]=="JP4-Story-"+sha(raw) and meta["run"]==RUN_ID,"進度版本不符。")
            completed=meta["completed"]
            names={"www/audio/voice/"+x for x in completed}|{"CelesVoice/progress.json","CelesVoice/report.tsv"}
            check(len(z.infolist())==len(names) and set(z.namelist())==names,"封裝檔名不符。")
            report=z.read("CelesVoice/report.tsv").decode("utf-8-sig").splitlines()[1:]
            good={line.split("\t")[2] for line in report if "\t完成\t" in line}
            check(len(report)==len(expected) and good==set(completed),"報告與音檔不符。")
            for n,v in tqdm(completed.items(),desc="讀回 Drive 音檔"):
                data=z.read("www/audio/voice/"+n)
                check(n in expected and expected[n]==v["key"] and sha(data)==v["sha256"] and valid_ogg(data),f"Drive 配音校驗失敗 {n}")
        print("Drive 已完成檔案校驗",len(completed),"段。")
        return bool(ACTIVE) and {r["file"] for r in ACTIVE}==set(completed)

    def sync_and_verify(local):
        from google.colab import drive
        remote=ROOT/"exports"/local.name
        print("等待同步並重新掛載 Drive，請依提示授權。")
        drive.flush_and_unmount()
        drive.mount("/content/drive")
        check(os.path.ismount("/content/drive"),"Drive 未重新掛載，不會斷線。")
        return verify_drive_zip(local,remote)

    def finish_safely():
        global _jp4_timer, PACKAGE
        PACKAGE=export_zip()
        safe=False
        if USE_DRIVE:
            try:
                safe=sync_and_verify(PACKAGE)
            except Exception:
                print("Drive 驗證失敗，取消斷線。請在左側檔案面板搜尋 CelesVoice_ 開頭的 ZIP。")
                if DOWNLOAD:
                    try: files.download(str(PACKAGE))
                    except Exception as err: print("瀏覽器下載未啟動，請改從檔案面板下載。")
                raise
        if DOWNLOAD:
            print("已要求下載。請在瀏覽器確認是否收到 ZIP。")
            files.download(str(PACKAGE))
        if not safe:
            print("未確認 Drive 已保存全部可合成的台詞，本次不會自動斷線。")
            return
        print("雲端副本已驗證，若未收到下載請查看 exports。")
        if AUTO_DISCONNECT:
            from google.colab import runtime
            # 先讓儲存格結束，釋放 Python 主執行緒處理瀏覽器的檔案傳輸請求。
            _jp4_timer=threading.Timer(600,runtime.unassign)
            _jp4_timer.daemon=True
            _jp4_timer.start()
            print("雲端備份已驗證，10 分鐘後釋放 GPU。取消請在新儲存格執行 _jp4_timer.cancel()。")
    finish_safely()
