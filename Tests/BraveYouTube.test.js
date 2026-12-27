const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const script = require('node:fs').readFileSync(__dirname + '/../Sources/BraveYouTube.js', 'utf8');
const header = [
    0x1a, 0x45, 0xdf, 0xa3, 0x84, 0, 0, 0, 0,
    0x18, 0x53, 0x80, 0x67, 0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x16, 0x54, 0xae, 0x6b, 0x88, 0xae, 0x86, 0xd7, 0x81, 0x01, 0x83, 0x81, 0x02
];
function cluster(time) {
    const frame = [1, 2, 3, 4, 5, 6, 7, 8];
    return [0x1f, 0x43, 0xb6, 0x75, 0x91,
        0xe7, 0x81, time,
        0xa3, 0x8c, 0x81, 0, 0, 0x80, ...frame];
}
const bytes = [...header, ...cluster(0), ...cluster(100)];
const firstCluster = header.length + 22;
const frameStart = header.length + 14;

function browser(busy = 0) {
    class BufferMock {
        mode = 'segments';
        timestampOffset = 0;
        appendBuffer(data) { (this.appended ??= []).push(data); }
    }
    class MediaSource { addSourceBuffer() { return new BufferMock(); } }
    const video = {readyState: 4, muted: false, currentTime: 0, playbackRate: 1,
        getBoundingClientRect: () => ({width: 10, height: 10, top: 0, left: 0, bottom: 10, right: 10})};
    let now = 0;
    const page = {
        video, MediaSource, atob, btoa, URL: {createObjectURL() {}}, calls: 0, liveNodes: 0,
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
            createBufferSource() {
                const node = {playbackRate: {}, connect() {}, start() { node.live = true; page.liveNodes++; },
                    stop() { if (node.live) { node.live = false; page.liveNodes--; } }};
                return node;
            }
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

test('audio frames are replaced with silence without changing WebM lengths', () => {
    const page = browser();
    const buffer = page.next();
    buffer.appendBuffer(Uint8Array.from(bytes));
    const track = page.media.get(page.video.srcObject);
    assert.equal(track.audioSanitized, true);
    const output = buffer.appended[0];
    assert.equal(output.length, bytes.length);
    assert.deepEqual(Array.from(output.slice(0, frameStart)), bytes.slice(0, frameStart));
    assert.deepEqual(Array.from(output.slice(frameStart, frameStart + 8)), [0xf8, 0xff, 0xfe, 0, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(output.slice(frameStart + 22, frameStart + 30)), [0xf8, 0xff, 0xfe, 0, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(output.slice(frameStart + 30)), bytes.slice(frameStart + 30));
});

test('busy bridge retries, switching Shorts restores audio and drops PCM', async () => {
    const page = browser(1);
    page.next().appendBuffer(Uint8Array.from(bytes.slice(0, firstCluster)));
    const track = page.media.get(page.video.srcObject);
    page.lcYouTube(true);
    await page.advance(0);
    await page.advance(99);
    assert.equal(page.calls, 1);
    assert.equal(page.video.muted, false);
    await page.advance(1);
    assert.equal(page.calls, 2);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
    const next = page.next();
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.equal(page.liveNodes, 0);
    assert.equal(track.segments[0].parts, undefined);
    next.appendBuffer(Uint8Array.from(bytes));
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
    page.video.currentTime = 30;
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.equal(page.liveNodes, 0);
    page.video.currentTime = 0;
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
    page.lcYouTube(false);
    assert.equal(page.video.muted, false);
    assert.ok(page.media.get(page.video.srcObject).segments.every(s => !s.parts));
});

test('persistent failure stops after three retries and leaves video unmuted', async () => {
    const page = browser(Infinity);
    page.next().appendBuffer(Uint8Array.from(bytes.slice(0, firstCluster)));
    page.lcYouTube(true);
    for (const ms of [0, 100, 200, 300, 400, 500]) await page.advance(ms);
    assert.equal(page.calls, 4);
    assert.equal(page.video.muted, false);
    assert.equal(page.liveNodes, 0);
});

test('hidden page keeps active route without layout and respects pause and disable', async () => {
    const page = browser();
    page.next().appendBuffer(Uint8Array.from(bytes));
    page.lcYouTube(true);
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
    page.document.hidden = true;
    page.document.querySelectorAll = () => [];
    page.document.visibilitychange();
    await page.advance(1000);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
    page.video.paused = true;
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.equal(page.liveNodes, 0);
    page.video.paused = false;
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
    page.lcYouTube(false);
    assert.equal(page.video.muted, false);
    assert.equal(page.liveNodes, 0);
});

test('site mute stops filtered audio without muting the video element', async () => {
    const page = browser();
    page.next().appendBuffer(Uint8Array.from(bytes));
    page.lcYouTube(true);
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
    page.video.muted = true;
    await page.advance(50);
    assert.equal(page.video.muted, true);
    assert.equal(page.liveNodes, 0);
    page.video.muted = false;
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
});

test('disabling the filter keeps routed playback on original PCM', async () => {
    const page = browser();
    page.next().appendBuffer(Uint8Array.from(bytes));
    page.lcYouTube(true);
    await page.advance(50);
    assert.ok(page.liveNodes > 0);
    page.lcYouTube(false);
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
    const parts = page.media.get(page.video.srcObject).segments.flatMap(s => s.parts || []);
    assert.ok(parts.some(part => part.audio && !part.pcm));
});

test('starts in bypass with the filter already off', async () => {
    const page = browser();
    page.next().appendBuffer(Uint8Array.from(bytes));
    await page.advance(50);
    assert.equal(page.video.muted, false);
    assert.ok(page.liveNodes > 0);
    const parts = page.media.get(page.video.srcObject).segments.flatMap(s => s.parts || []);
    assert.ok(parts.some(part => part.audio && !part.pcm));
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
