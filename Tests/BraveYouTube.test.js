const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const script = require('node:fs').readFileSync(__dirname + '/../Sources/BraveYouTube.js', 'utf8');
const bytes = [0x1a,0x45,0xdf,0xa3, ...[0,100].flatMap(t => [0x1f,0x43,0xb6,0x75,0x83,0xe7,0x81,t])];

function browser(busy = 0) {
    class BufferMock {
        mode = 'segments';
        timestampOffset = 0;
        appendBuffer() {}
    }
    class MediaSource { addSourceBuffer() { return new BufferMock(); } }
    const video = {readyState: 4, muted: false, currentTime: 0, playbackRate: 1,
        getBoundingClientRect: () => ({width: 10, height: 10, top: 0, left: 0, bottom: 10, right: 10})};
    let now = 0;
    const page = {
        video, MediaSource, atob, btoa, URL: {createObjectURL() {}}, calls: 0,
        location: {hostname: 'm.youtube.com', pathname: '/shorts/1'},
        performance: {now: () => now}, innerHeight: 100, innerWidth: 100,
        document: {querySelectorAll: () => [video], addEventListener(name, fn) { this[name] = fn; }},
        setInterval(fn) { page.tick = fn; }, clearInterval() {},
        webkit: {messageHandlers: {lcYouTubeAudio: {async postMessage(message) {
            if (message.data) return ++page.calls <= busy ? null : message.data;
        }}}},
        OfflineAudioContext: class {
            async decodeAudioData() { return {length: 4800, getChannelData: () => new Float32Array(4800)}; }
        },
        AudioBuffer: class { duration = 0.1; copyToChannel() {} },
        AudioContext: class {
            state = 'running'; currentTime = 0;
            createBufferSource() { return {playbackRate: {}, connect() {}, start() {}, stop() {}}; }
        },
        async advance(ms) {
            now += ms;
            page.tick();
            await new Promise(resolve => setImmediate(resolve));
        },
        next() {
            video.srcObject = new MediaSource();
            return video.srcObject.addSourceBuffer('audio/webm; codecs=opus');
        }
    };
    vm.runInNewContext(script.replace('const media =', 'globalThis.media ='), page);
    return page;
}

test('every split of the header and two clusters preserves timestamps', () => {
    const page = browser();
    for (let cut = 0; cut <= bytes.length; cut++) {
        const buffer = page.next();
        buffer.appendBuffer(Uint8Array.from(bytes.slice(0, cut)));
        buffer.appendBuffer(Uint8Array.from(bytes.slice(cut)));
        assert.deepEqual(Array.from(page.media.get(page.video.srcObject).segments, s => s.start), [0, 0.1], 'cut ' + cut);
    }
});

test('busy bridge retries, switching Shorts restores audio and drops PCM', async () => {
    const page = browser(1);
    page.next().appendBuffer(Uint8Array.from(bytes.slice(0,12)));
    const track = page.media.get(page.video.srcObject);
    page.lcYouTube(true);
    await page.advance(0);
    await page.advance(99);
    assert.equal(page.calls, 1);
    assert.equal(page.video.muted, false);
    await page.advance(1);
    assert.equal(page.calls, 2);
    assert.equal(page.video.muted, true);
    const next = page.next();
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.equal(track.segments[0].parts, undefined);
    next.appendBuffer(Uint8Array.from(bytes));
    await page.advance(50);
    assert.equal(page.video.muted, true);
    page.video.currentTime = 30;
    await page.advance(50);
    assert.equal(page.video.muted, false);
    page.video.currentTime = 0;
    await page.advance(50);
    assert.equal(page.video.muted, true);
    page.lcYouTube(false);
    assert.equal(page.video.muted, false);
    assert.ok(page.media.get(page.video.srcObject).segments.every(s => !s.parts));
});

test('persistent failure stops after three retries and leaves original audio on', async () => {
    const page = browser(Infinity);
    page.next().appendBuffer(Uint8Array.from(bytes.slice(0,12)));
    page.lcYouTube(true);
    for (const ms of [0, 100, 200, 300, 400, 500]) await page.advance(ms);
    assert.equal(page.calls, 4);
    assert.equal(page.video.muted, false);
});

test('hidden page keeps active route without layout and respects pause and disable', async () => {
    const page = browser();
    page.next().appendBuffer(Uint8Array.from(bytes));
    page.lcYouTube(true);
    await page.advance(50);
    assert.equal(page.video.muted, true);
    page.document.hidden = true;
    page.document.querySelectorAll = () => [];
    page.document.visibilitychange();
    await page.advance(1000);
    assert.equal(page.video.muted, true);
    page.video.paused = true;
    await page.advance(50);
    assert.equal(page.video.muted, false);
    page.video.paused = false;
    await page.advance(50);
    assert.equal(page.video.muted, true);
    page.lcYouTube(false);
    assert.equal(page.video.muted, false);
});

test('only an armed transition may recover a single immediate pause', async () => {
    const page = browser();
    page.next().appendBuffer(Uint8Array.from(bytes));
    page.lcYouTube(true);
    await page.advance(50);
    let resumes = 0;
    page.video.play = async () => { resumes++; page.video.paused = false; };
    page.lcYouTubeBackground(true);
    page.document.hidden = true;
    page.video.paused = true;
    page.document.pause({target: page.video});
    assert.equal(resumes, 0);
    page.lcYouTubeBackground(2);
    await page.advance(50);
    assert.equal(resumes, 1);
    page.video.paused = true;
    page.document.pause({target: page.video});
    assert.equal(resumes, 1);
    assert.equal(page.video.muted, false);
});
