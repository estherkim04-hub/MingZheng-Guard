"""Transcribe a short synthetic dictation on the CPU, after recording has stopped.

The transcript is returned as heard. Drug names and stop or denial words that only sound
similar are listed as suggestions for the doctor to choose from. Nothing is corrected automatically.

  python asr.py --setup             download the speech model once (about 240 MB)
  python asr.py < dictation.wav     transcribe one 16 kHz mono 16-bit WAV as JSON
"""
import hashlib
import io
import json
import os
import re
import sys
import wave
from pathlib import Path

RATE = 16000
MAX_SECONDS = 60
MAX_BYTES = RATE*2*MAX_SECONDS+4096
# SenseVoice-Small converted to ONNX (int8). Pinned so a changed file is never loaded unnoticed.
REPO = 'csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17'
REVISION = '2365baeacb507f821a0c8120fcee3d484dba7a07'
FILES = {'model.int8.onnx':'c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51',
         'tokens.txt':'f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc'}
MODEL = 'SenseVoice-Small'
# Pinyin edits allowed per letter of the drug name. Two-character names must sound identical.
MAX_DISTANCE = 0.25
# Words that flip a drug's status. Suggested only when the sound is identical.
CLUES = ('停用', '停药', '否认', '既往')
# Same names as COMMON_HERBS27 in orbit.js.
QUICK_HERBS = set('当归 白芍 川芎 生地黄 白蒺藜 防风 荆芥 何首乌 生何首乌 制何首乌 黄芪 甘草 炙甘草 黄药子 海藻 党参 白术 茯苓 陈皮 山药 '
                  '半夏 法半夏 姜半夏 生半夏 附子 制附子 黑顺片 丹参 三七 人参 麦冬 枸杞子 柴胡 郁金 白花蛇舌草 半枝莲 薏苡仁'.split())
NUMBER = '[0-9零一二两三四五六七八九十百半]+'
AMOUNT = NUMBER+'(?:毫克|克|g|mg|丸|袋|粒|片)'
# Ordinary words inside a dictated formula.
FILLER = (NUMBER+'(?:毫克|克|丸|袋|粒|片|剂|付|帖|次|天|日|周)|今[日天]|处方|拟方|方子|中药|药|每[日天次]|水煎服?|煎服|先煎|后下|包煎|冲服|同煎|'
          '散剂|颗粒|饮片|目前|服用|自行|使用|然后|还有|以及|另外|再加|加上|改成|改为|换成|去掉|不用|停用|停药|否认|没有|既往|各|加|减|去|和|与|及|是|用|开|吃|有|的|了|等')
HAN = re.compile('[\u4e00-\u9fff]+')


def folder():
    return Path(os.getenv('GUARD_ASR_DIR') or Path(__file__).with_name('models')/'sensevoice')


def ready():
    from importlib.util import find_spec
    return all((folder()/f).is_file() for f in FILES) and all(find_spec(m) for m in ('sherpa_onnx','pypinyin','numpy'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def setup():
    import ssl
    from urllib.request import urlopen
    import certifi
    # python.org builds on macOS ship without root certificates.
    trust = ssl.create_default_context()
    trust.load_verify_locations(certifi.where())
    host = os.getenv('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
    folder().mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = folder()/name
        if path.is_file() and digest(path) == expected:
            print(name, 'OK')
            continue
        print('Downloading', name)
        part = path.with_suffix('.part')
        with urlopen(f'{host}/{REPO}/resolve/{REVISION}/{name}', timeout=60, context=trust) as source, part.open('wb') as out:
            for block in iter(lambda: source.read(1 << 20), b''):
                out.write(block)
        if digest(part) != expected:
            part.unlink()
            raise SystemExit(name+': checksum mismatch, file discarded')
        part.replace(path)
    print('Voice model ready:', folder())


def samples(blob):
    """Float samples from a 16 kHz mono 16-bit WAV. ValueError for anything else."""
    import numpy as np
    try:
        with wave.open(io.BytesIO(blob)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
                raise ValueError('format')
            data = np.frombuffer(w.readframes(RATE*MAX_SECONDS+1), '<i2').astype('float32')/32768
    except (wave.Error, EOFError) as exc:
        raise ValueError('format') from exc
    if len(data) > RATE*MAX_SECONDS:
        raise ValueError('length')
    return data


def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        old, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(old[j]+1, row[-1]+1, old[j-1]+(x != y)))
    return row[-1]


def herbs():
    """Herb names from the product ingredients plus the quick-entry list in orbit.js (test_asr.py compares both)."""
    rows = json.loads(Path(__file__).with_name('products26.json').read_text('utf8'))['rows']
    return QUICK_HERBS | {n for r in rows for n in r['items'] if HAN.fullmatch(n) and 2 <= len(n) <= 6}


def herb_names():
    from intake import TERMS
    return herbs() | {n for kind, n, _ in TERMS if kind == '草药' and HAN.fullmatch(n)}


def herb_spans(plain, plants):
    from medlist import PRODUCTS
    names = sorted({*plants, *filter(HAN.fullmatch, PRODUCTS)}, key=len, reverse=True)
    return [m.span() for m in re.finditer('|'.join(names), plain)]


def layout(text, suggestions):
    """Where names run together without a pause mark, and whether the text reads like a formula. No word changes."""
    from intake import fold
    items = herb_spans(fold(text), herb_names())
    items += [(s['start'], s['end']) for s in suggestions if not any(s['start'] < b and a < s['end'] for a, b in items)]
    return dict(breaks=sorted({a for a, _ in items} & {b for _, b in items}), formula=len(items) > 2)


def unlisted(text, listed, taken):
    """Two to four characters standing in a list of herbs that match no listed name."""
    for sentence in re.finditer('[^。！？；;\n]+', text):
        a, b = sentence.span()
        spans = [s for s in listed if a <= s[0] and s[1] <= b]
        if len(spans) < 2:
            continue
        # Between two herbs any leftover counts. At either end it must be set off like a list item.
        head = re.search(r'([\u4e00-\u9fff]+)(?:'+AMOUNT+r')?[、，,\s]*$', text[a:spans[0][0]])
        tail = re.match(r'[、\s]*([\u4e00-\u9fff]+)(?='+AMOUNT+r'|[、，,]|$)', text[spans[-1][1]:b])
        gaps = [(x[1], y[0]) for x, y in zip(spans, spans[1:])]
        if head and head.end(1) < len(head.string):
            gaps.append((a+head.start(1), a+head.end(1)))
        if tail and (tail.start(1) or tail.end() < len(tail.string)):
            gaps.append((spans[-1][1]+tail.start(1), spans[-1][1]+tail.end(1)))
        for x, y in gaps:
            for m in re.finditer('[\u4e00-\u9fff]+', re.sub(FILLER, lambda m: ' '*len(m[0]), text[x:y])):
                i, j = x+m.start(), x+m.end()
                if 2 <= j-i <= 4 and not any(i < q and p < j for p, q in taken):
                    yield i, j


def suggest(text):
    """Spans to settle by hand: they sound like a listed name, or stand in a herb list without being one.

    Up to three names each. names is empty when nothing listed comes close.
    """
    from pypinyin import lazy_pinyin
    from intake import TERMS, fold
    from medlist import MEDS
    plain = fold(text)
    plants = herb_names()
    listed = herb_spans(plain, plants)
    known = listed+[m.span() for _, _, pattern in TERMS for m in re.finditer(pattern, plain, re.I)]
    known += [m.span() for m in re.finditer('|'.join(CLUES), plain)]
    names = {n: lazy_pinyin(n) for kind, n, _ in TERMS if kind in MEDS and HAN.fullmatch(n)}
    everyday = {*names, *QUICK_HERBS, *CLUES}
    names.update((n, lazy_pinyin(n)) for n in (*plants, *CLUES))
    starts, ends = {a for a, _ in listed}, {b for _, b in listed}

    def item(a, b):
        """Whether a span is placed like an item of a herb list. Rare names need this to rule out ordinary words."""
        return (a in ends or b in starts or plain[a-1:a] == '、' or plain[b:b+1] == '、'
                or re.match(AMOUNT, plain[b:]))

    found = []
    for run in HAN.finditer(plain):
        sounds = lazy_pinyin(run[0])
        for name, syllables in names.items():
            target = ''.join(syllables)
            size = len(name)
            for n in ({size} if size == 2 else {max(3, size-1), size, size+1}):
                for i in range(len(run[0])-n+1):
                    a, b = run.start()+i, run.start()+i+n
                    if any(a < y and x < b for x, y in known):
                        continue
                    heard = ''.join(sounds[i:i+n])
                    if abs(len(heard)-len(target)) > MAX_DISTANCE*len(target):
                        continue
                    d = distance(heard, target)/len(target)
                    if (d == 0 or size > 2 and d <= MAX_DISTANCE) and (name in everyday or item(a, b)):
                        found.append((d, abs(n-size), a, b, name))
    out = []
    for d, _, a, b, name in sorted(found):
        same = next((s for s in out if a < s['end'] and s['start'] < b), None)
        if not same:
            out.append(dict(start=a, end=b, raw=text[a:b], names=[name]))
        elif name not in same['names'] and len(same['names']) < 3:
            same['names'].append(name)
    listed = sorted(listed+[(s['start'], s['end']) for s in out if s['names'][0] in plants])
    for a, b in list(unlisted(plain, listed, known+[(s['start'], s['end']) for s in out])):
        raw = plain[a:b]
        sound = ''.join(lazy_pinyin(raw))
        near = [(-sum(x == y for x, y in zip(raw, n)), distance(sound, ''.join(names[n])), n not in QUICK_HERBS, n)
                for n in plants if len(n) == len(raw) and 2*sum(x == y for x, y in zip(raw, n)) >= len(raw)]
        out.append(dict(start=a, end=b, raw=text[a:b], names=[n[-1] for n in sorted(near)[:3]]))
    return sorted(out, key=lambda s: s['start'])


def transcribe(blob):
    try:
        audio = samples(blob)
    except ValueError as exc:
        return {'warning': '录音超过 60 秒，请分段口述' if str(exc) == 'length' else '无法读取录音，请重新录制'}
    if len(audio) < RATE*0.4 or abs(audio).max() < 0.01:
        return {'warning': '录音过短或没有声音，请检查麦克风后重录'}
    import sherpa_onnx
    engine = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(folder()/'model.int8.onnx'), tokens=str(folder()/'tokens.txt'),
        num_threads=min(4, os.cpu_count() or 1), use_itn=True, language='auto')
    stream = engine.create_stream()
    stream.accept_waveform(RATE, audio)
    engine.decode_stream(stream)
    text = stream.result.text.strip()
    if not HAN.search(text) and not re.search('[A-Za-z0-9]', text):
        return {'warning': '未识别到语音，请重新录制或手工输入'}
    found = suggest(text)
    return dict(text=text, suggestions=found, **layout(text, found), seconds=round(len(audio)/RATE, 1), engine=MODEL)


if __name__ == '__main__':
    if sys.argv[1:] == ['--setup']:
        setup()
    else:
        print(json.dumps(transcribe(sys.stdin.buffer.read(MAX_BYTES+1))))
