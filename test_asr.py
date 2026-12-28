import io
import json
import struct
import subprocess
import unittest
import wave
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import asr
from guard import app

HEADERS = {'X-Guard':'assist','X-Synthetic':'yes','Content-Type':'audio/wav'}


def clip(seconds=1, rate=16000, level=8000):
    out = io.BytesIO()
    with wave.open(out, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack('<hh', level, -level)*int(rate*seconds/2))
    return out.getvalue()


class Endpoint(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def post(self, blob, **headers):
        return self.client.post('/api/asr', headers=dict(HEADERS, **headers), data=blob)

    @patch('asr.ready', return_value=False)
    def test_missing_model(self, _):
        r = self.post(clip())
        self.assertEqual(r.status_code, 503)
        self.assertIn('语音模型未就绪', r.json['error'])

    @patch('asr.ready', return_value=True)
    def test_guards(self, _):
        self.assertEqual(self.post(b'not audio').status_code, 400)
        self.assertEqual(self.post(clip(61)).status_code, 400)
        self.assertEqual(self.post(clip(), **{'X-Synthetic':'no'}).status_code, 400)
        self.assertEqual(self.post(clip(), **{'X-Guard':'other'}).status_code, 400)
        self.assertEqual(self.post(clip(), **{'Content-Type':'image/jpeg'}).status_code, 400)

    @patch('asr.ready', return_value=True)
    @patch('assist099.subprocess.run')
    def test_result_and_failure(self, run, _):
        body = {'text':'目前服用华法林。','suggestions':[]}
        run.return_value = subprocess.CompletedProcess([], 0, json.dumps(body).encode(), b'')
        r = self.post(clip(59))
        self.assertEqual((r.status_code, r.json), (200, body))
        run.return_value = subprocess.CompletedProcess([], 1, b'', b'boom')
        self.assertEqual(self.post(clip()).status_code, 503)
        run.side_effect = subprocess.TimeoutExpired('asr', 60)
        self.assertEqual(self.post(clip()).status_code, 503)
        run.side_effect = None
        run.return_value = subprocess.CompletedProcess([], 0, json.dumps(body).encode(), b'')
        self.assertEqual(self.post(clip()).status_code, 200)


@unittest.skipUnless(find_spec('numpy'), 'voice requirements not installed')
class Audio(unittest.TestCase):
    def test_unusable_audio(self):
        self.assertIn('过短或没有声音', asr.transcribe(clip(level=0))['warning'])
        self.assertIn('过短或没有声音', asr.transcribe(clip(.2))['warning'])
        self.assertIn('无法读取', asr.transcribe(clip(rate=8000))['warning'])
        self.assertIn('无法读取', asr.transcribe(b'RIFF')['warning'])
        self.assertIn('超过 60 秒', asr.transcribe(clip(61))['warning'])


@unittest.skipUnless(find_spec('pypinyin'), 'voice requirements not installed')
class Suggest(unittest.TestCase):
    def names(self, text):
        found = asr.suggest(text)
        for s in found:
            self.assertEqual(text[s['start']:s['end']], s['raw'])
        return [(s['raw'], s['names'][0]) for s in found]

    def test_heard_names(self):
        # Wrong transcripts seen in the synthetic voice test.
        self.assertEqual(self.names('上周已经停用力巴沙班了。'), [('力巴沙班','利伐沙班')])
        self.assertEqual(self.names('医生让我把奥沙利博换成伊利替康。'), [('奥沙利博','奥沙利铂'),('伊利替康','伊立替康')])
        self.assertEqual(self.names('绿比格雷一直在吃，没有停。'), [('绿比格雷','氯吡格雷')])
        self.assertEqual(self.names('黄芪30克，白竹15克。'), [('白竹','白术')])

    def test_misheard_herbs(self):
        # First microphone test. 房风 sounds like 防风; 川刺 is flagged because it stands in a herb list.
        text = '白芍当归川刺生地黄房风、何首乌、黄芪甘草、黄药子。'
        self.assertEqual(self.names(text), [('川刺','川芎'),('房风','防风')])
        plan = asr.layout(text, asr.suggest(text))
        self.assertTrue(plan['formula'])
        self.assertEqual([text[:i][-1]+text[i] for i in plan['breaks']], ['芍当','归川','刺生','黄房','芪甘'])
        self.assertEqual(self.names('当归10克、白吉利10克、房风9克'), [('白吉利','白蒺藜'),('房风','防风')])

    def test_unknown_item(self):
        self.assertEqual([(s['raw'], s['names']) for s in asr.suggest('黄芪、当归、阿猫阿狗、白术')], [('阿猫阿狗', [])])

    def test_quick_herbs_match_page(self):
        page = Path('orbit.js').read_text('utf8').split('COMMON_HERBS27=[')[1].split(']')[0]
        self.assertEqual(set(page.replace("'", '').split(',')), asr.QUICK_HERBS)

    def test_status_words(self):
        self.assertEqual(self.names('上周婷用伊立替康。'), [('婷用','停用')])

    def test_no_suggestion(self):
        # Written correctly, Traditional, not listed, or a different herb with a close sound.
        for text in ('目前服用伊立替康、利伐沙班。','目前服用華法林。','目前服用艾多沙班。','黄芩10克，白芍15克。',
                     '最近胃口不好，晚上睡不着，没有发烧。','胰腺癌术后，肿瘤病史明确。',
                     '处方是黄芪、白术，每天一剂，水煎服七剂。','患者说昨天买了黄芪、当归，回家自己煮。','附子理中丸、海藻10克、党参15克。'):
            self.assertEqual(self.names(text), [], text)


@unittest.skipUnless(asr.ready(), 'voice model not installed')
class Model(unittest.TestCase):
    def test_sample(self):
        d = asr.transcribe(Path('samples/synthetic-voice/dictation.wav').read_bytes())
        self.assertIn('胰腺癌术后', d['text'])
        self.assertIn('利伐沙班', d['text']+str(d['suggestions']))


if __name__ == '__main__':
    unittest.main()
