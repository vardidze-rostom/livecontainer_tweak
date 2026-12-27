const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const script = fs.readFileSync(__dirname + '/../Sources/Brave.js', 'utf8');

function page() {
    const requests = [];
    const handlers = {};
    let processor;
    const video = {paused: false, ended: false, muted: false, readyState: 2,
        currentSrc: 'https://example.com/video.mp4', src: 'https://example.com/video.mp4',
        crossOrigin: null};
    const context = {
        state: 'running', sampleRate: 48000, destination: {},
        resume: () => Promise.resolve(),
        onstatechange: null,
        createScriptProcessor() {
            return processor = {connect() {}, disconnect() {}};
        },
        createMediaElementSource() { return {connect() {}, disconnect() {}}; }
    };
    const sandbox = {
        console, URL, btoa, atob, Float32Array, Uint8Array,
        lcEnabled: true,
        performance: {now: () => 0, getEntriesByType: () => []},
        location: {hostname: 'example.com', origin: 'https://example.com',
                   pathname: '/watch', href: 'https://example.com/watch?v=1'},
        document: {
            querySelectorAll: () => [video],
            addEventListener(name, fn) { (handlers[name] ??= []).push(fn); }
        },
        webkit: {messageHandlers: {lcMusic: {postMessage(message) {
            if (!message || typeof message !== 'object') return undefined;
            let resolve;
            const reply = new Promise(done => { resolve = done; });
            requests.push({message, resolve});
            return reply;
        }}}},
        AudioContext: class {
            constructor() { return context; }
        }
    };
    sandbox.globalThis = sandbox;
    vm.runInNewContext(script, sandbox);
    function audio(value) {
        return new Float32Array(4096).fill(value);
    }
    function run(left) {
        const right = new Float32Array(left);
        const out = [new Float32Array(4096), new Float32Array(4096)];
        processor.onaudioprocess({
            inputBuffer: {length: 4096, getChannelData: channel => channel ? right : left},
            outputBuffer: {getChannelData: channel => out[channel]}
        });
        return out[0];
    }
    function processed(value) {
        return Buffer.from(new Float32Array(4096).fill(value).buffer).toString('base64');
    }
    return {video, requests, handlers, sandbox, run, audio, processed};
}

test('seek clears queued audio and starts a new filter stream', async () => {
    const p = page();
    assert.ok(p.sandbox.lcFilter);
    assert.equal(p.requests.length, 0);

    const first = p.run(p.audio(.25));
    const second = p.run(p.audio(.25));
    assert.equal(first[0], .25);
    assert.equal(second[0], .25);
    assert.equal(p.requests.length, 2);
    const stream = p.requests[0].message.stream;
    assert.equal(stream, p.requests[1].message.stream);

    p.handlers.seeking[0]({target: p.video});
    const resumed = p.run(p.audio(.25));
    assert.equal(resumed[0], .25);
    assert.equal(p.requests.length, 3);
    assert.equal(p.requests[2].message.stream, stream + 1);

    p.requests[0].resolve(p.processed(.75));
    p.requests[2].resolve(p.processed(.5));
    await new Promise(done => setImmediate(done));
    const next = p.run(p.audio(.25));
    assert.equal(next[0], .5);

    p.requests[1].resolve(p.processed(.9));
    await new Promise(done => setImmediate(done));
    const afterStale = p.run(p.audio(.25));
    assert.equal(afterStale[0], .25);
});

test('emptied video restarts the filter stream too', () => {
    const p = page();
    p.run(p.audio(.2));
    const stream = p.requests[0].message.stream;
    p.handlers.emptied[0]({target: p.video});
    p.run(p.audio(.2));
    assert.equal(p.requests.at(-1).message.stream, stream + 1);
});
