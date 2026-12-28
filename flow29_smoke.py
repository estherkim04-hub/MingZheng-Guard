"""Dictation flow: fake microphone, transcript, drug choice, then the existing sorting step.

  python flow29_smoke.py [screenshot folder]

Uses a fixed transcript so it runs without the voice model, but needs pypinyin. With the model installed it also
sends samples/synthetic-voice/dictation.wav through the real transcription.
"""
import json,sys,threading
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from werkzeug.serving import make_server
import asr
from guard import app

WAV=Path('samples/synthetic-voice/dictation.wav').resolve()
FIXED=dict(text='合成病例。目前服用力巴沙班，每天一次。上周停用伊利替康。',seconds=9.7,engine='test',suggestions=[
    dict(start=9,end=13,raw='力巴沙班',names=['利伐沙班','阿哌沙班']),dict(start=23,end=27,raw='伊利替康',names=['伊立替康'])])
snaps=Path(sys.argv[1]) if len(sys.argv)>1 else None
if snaps:
    snaps.mkdir(parents=True,exist_ok=True)
server=make_server('127.0.0.1',0,app,threaded=True)
threading.Thread(target=server.serve_forever,daemon=True).start()
with sync_playwright() as pw:
    b=pw.chromium.launch(args=['--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',f'--use-file-for-fake-audio-capture={WAV}'])
    p=b.new_page(viewport=dict(width=1440,height=1000))
    errors=[];sent=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.set_default_timeout(10000)
    p.goto(f'http://127.0.0.1:{server.server_port}/')
    reply=dict(status=200,json=FIXED)
    def answer(route):
        sent.append(route.request.post_data_buffer)
        route.fulfill(**reply)
    p.route('**/api/asr',answer)
    p.click('#orb-import20 summary')
    mic,out,box=p.locator('#orb-mic29'),p.locator('#orb-voiceOut29'),p.locator('#orb-paste20')
    # Record, stop, transcribe. Nothing is sent before the stop.
    mic.click()
    expect(mic).to_have_text('停止录音')
    expect(out).to_contain_text('正在录音 1 /')
    expect(p.locator('#orb-sort20')).to_be_disabled()
    assert not sent
    mic.click()
    fill=out.get_by_role('button',name='填入下方文本框')
    expect(out).to_contain_text('还有 2 处用词待核对')
    expect(fill).to_be_disabled()
    expect(mic).to_have_text('开始口述')
    assert len(asr.samples(sent[0]))>asr.RATE
    assert box.input_value()==''
    if snaps:
        out.scroll_into_view_if_needed()
        p.screenshot(path=str(snaps/'voice.png'))
    # One name chosen, one kept as heard. The original transcript stays visible.
    out.get_by_role('button',name='利伐沙班',exact=True).click()
    expect(fill).to_be_disabled()
    out.locator('.pick29').nth(1).get_by_role('button',name='都不是，保留原文').click()
    fill.click()
    assert box.input_value()=='合成病例。\n目前服用利伐沙班，每天一次。\n上周停用伊利替康。'
    expect(out.locator('.heard29')).to_contain_text('力巴沙班')
    p.route('**/api/partition',lambda r:r.fulfill(status=503))
    p.click('#orb-sort20')
    expect(p.locator('#orb-med20')).to_have_value('目前服用利伐沙班，每天一次。')
    # The unlisted name is not dropped: it stays where the doctor can see it.
    expect(p.locator('#orb-note15')).to_have_value('上周停用伊利替康。')
    # A formula read out without pauses, as in the first microphone test: 川芎 and 防风 were misheard.
    herbs='白芍当归川刺生地黄房风、何首乌、黄芪甘草、黄药子。'
    found=asr.suggest(herbs)
    reply=dict(status=200,json=dict(text=herbs,suggestions=found,**asr.layout(herbs,found)))
    box.fill('合成测试')
    p.set_input_files('#orb-voiceFile29',WAV)
    use=out.get_by_role('button',name='作为今日拟方填入')
    expect(use).to_be_disabled()
    if snaps:
        out.scroll_into_view_if_needed()
        p.screenshot(path=str(snaps/'herbs.png'))
    for name in ('川芎','防风'):
        out.get_by_role('button',name=name,exact=True).click()
    use.click()
    assert box.input_value()=='合成测试\n今日拟方：白芍、当归、川芎、生地黄、防风、何首乌、黄芪、甘草、黄药子'
    p.click('#orb-sort20')
    expect(p.locator('#orb-rxBody27 tr')).to_have_count(9)
    # Failure and warning messages leave the text box alone and unlock the page.
    for r,message in ((dict(status=503,json=dict(error='语音模型未就绪，请先安装语音组件，或手工输入')),'语音模型未就绪'),
                      (dict(status=200,json=dict(warning='录音过短或没有声音，请检查麦克风后重录')),'录音过短')):
        reply=r
        before=box.input_value()
        p.set_input_files('#orb-voiceFile29',WAV)
        expect(out).to_contain_text(message)
        expect(mic).to_be_enabled()
        assert box.input_value()==before
    p.click('#orb-language')
    expect(mic).to_have_text('Start dictation')
    p.click('#orb-language')
    p.unroute('**/api/asr')
    if asr.ready():
        p.set_input_files('#orb-voiceFile29',WAV)
        expect(out.locator('.heard29')).to_contain_text('胰腺癌术后',timeout=30000)
        if snaps:
            out.scroll_into_view_if_needed()
            p.screenshot(path=str(snaps/'voice_real.png'))
    for w in (375,1024):
        p.set_viewport_size(dict(width=w,height=840))
        assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),w
    # The offline page has no server, so dictation is hidden there.
    p.goto(Path('docs/index.html').resolve().as_uri())
    assert p.locator('#orb-mic29').count()==0 or p.locator('#orb-mic29').is_hidden()
    assert not errors,errors
    b.close()
print('dictation flow OK'+('' if asr.ready() else ' (voice model not installed, real transcription skipped)'))
