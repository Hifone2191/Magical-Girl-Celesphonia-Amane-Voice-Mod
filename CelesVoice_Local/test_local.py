"""Local regression tests. No model, network, GPU or personal recordings required."""
import contextlib, io, json, sys, tempfile, zipfile, wave, array, subprocess
from pathlib import Path
from unittest.mock import patch
import CelesVoice_Local as cv

STUB = r"""
import sys, json
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert c["backend"] in ("cpu","cuda")
if c.get('full_ref'):
    assert sum(c["full_ref"]["lengths"])==c["full_ref"]["samples"]
print('@@CV '+json.dumps({'kind':'ready'}),flush=True)
for item in c['rows']:
    (Path(c["stage"])/item['file']).write_bytes(b'OggS' + b'\x01vorbis'+bytes(720))
    print('@@CV '+json.dumps({'kind':'ok','block':item['block']}),flush=True)
print('@@CV '+json.dumps({'kind':'end'}))
"""

def tests(base):
    folder=base/'配音 & 測試'
    folder.mkdir()
    wav=folder/'reference.wav'
    frames=48000*30+17
    buf=array.array('h',[125,-50])*((frames+1)//2)
    with wave.open(str(wav),'wb') as w:
        w.setparams((1,2,48000,0,'NONE','not compressed'))
        w.writeframes(buf[:frames].tobytes())
    with wave.open(str(wav),'rb') as w:
        data=cv.inspect_pcm(w,15)
        assert sum(data['lengths'])==frames and len(data['lengths'])==3 and data['peak']==125
    for f in ('COM1.ogg','../x.ogg','x/y.ogg','/x.ogg','bad.mp3'):
        try: cv.load_script(json.dumps(dict(block=1,file=f,text='OK')).encode())
        except ValueError: pass
        else: raise AssertionError(f)
    def fake_tools(device):
        cv.PY=sys.executable
        cv.FF='stub_ffmpeg'
        cv.REPO=folder
        cv.ENV=cv.get_env()
    original=subprocess.run
    def sandbox(cmd,*a,**kw):
        if cmd[0]=='stub_ffmpeg':
            Path(cmd[-1]).write_bytes(wav.read_bytes())
            return
        return original(cmd,*a,**kw)
    def invoke(*flags,dest=folder):
        args=cv.parser().parse_args(['--output',str(dest),'--voice',str(wav),*flags])
        return cv.run(args)
    with patch.object(cv,"WORKER",STUB),patch.object(cv,"prepare_tools",fake_tools),patch.object(subprocess,"run",sandbox):
        partial=invoke('--demo','--limit','1','--device','cpu')
        assert len(cv.DONE)==1 and not cv.verify_zip(partial)
        first=next(iter(cv.DONE.values()))
        stamp=first.stat().st_mtime_ns
        full=invoke('--demo','--device','cpu')
        assert len(cv.DONE)==3 and cv.verify_zip(full)
        assert first.stat().st_mtime_ns==stamp and first in cv.DONE.values()
        preview=invoke('--demo','--preview')
        assert len(list(preview.glob('*.ogg')))==3
        first.write_bytes(b'damaged')
        fixed=invoke('--demo')
        assert cv.verify_zip(fixed) and first.stat().st_mtime_ns!=stamp
        restored=invoke('--demo','--restore',str(full),dest=folder/'restored')
        assert len(cv.DONE)==3 and cv.verify_zip(restored)
        try:invoke('--demo','--restore',str(full),'--chunk','10')
        except ValueError:pass
        else:raise AssertionError('wrong profile accepted')
        raw='{"block":7,"file":"line_07.ogg","text":"テスト"}\n{"block":8,"file":"line_08.ogg","text":"…"}\n'
        path=folder/'腳本.jsonl'
        path.write_text(raw,encoding='utf-8-sig')
        final=invoke('--script',str(path),'--ids','7-8')
        assert cv.verify_zip(final)
        with zipfile.ZipFile(final) as z:
            assert sorted(z.namelist())==['CelesVoice/progress.json','CelesVoice/report.tsv','www/audio/voice/line_07.ogg']
        with patch.object(cv,"prepare_tools",side_effect=AssertionError('export should not load models')):
            assert cv.verify_zip(invoke('--export-only'))
        p=original([sys.executable,'-B','-X','utf8',cv.__file__,'--export-only','--output',folder],capture_output=True)
        assert p.returncode==0,p.stderr
        assert not list(folder.glob('session-*'))
        original_execute=cv.execute
        def pause_once(rows,**kw):
            original_execute(rows[:1],n=1,limit=1,device="cpu")
            cv.STOP.set()
        with patch.object(cv,"execute",pause_once):
            try:invoke('--demo',dest=folder/'pause')
            except InterruptedError:pass
            else:raise AssertionError('pause ignored')
            finally:cv.STOP.clear()
        assert len(cv.DONE)==1
        assert cv.verify_zip(invoke('--demo',dest=folder/'pause'))
    print("PASS - pause and resume")
    print("PASS - complete PCM coverage, Windows names, JSONL, test worker, cache resume and repair, ZIP restore, preview, offline export.")

if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        tests(Path(tmp))
