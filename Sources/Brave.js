(() => {
    if (globalThis.lcFilter) return globalThis.lcFilter();
    const bridge = webkit.messageHandlers.lcMusic;
    const tracks = new WeakMap();
    let active;
    let context;
    let serial = Date.now();
    let diagnosedVideo;
    let diagnosis;

    function inspectSource(video, url) {
        const kinds = new Set();
        for (const entry of performance.getEntriesByType('resource')) {
            const resource = new URL(entry.name);
            if (resource.pathname.includes('.m3u8')) kinds.add('HLS');
            if (resource.pathname.includes('.mpd')) kinds.add('DASH');
            if (resource.pathname.includes('/videoplayback')) kinds.add('videoplayback');
        }
        const route = location.pathname.startsWith('/shorts/') ? 'shorts' :
            location.pathname === '/watch' ? 'watch' : 'other';
        const source = video.srcObject ? 'srcObject' : url.protocol === 'blob:' ? 'blob' :
            url.pathname.includes('.m3u8') ? 'HLS' :
            url.origin === location.origin ? 'same origin' : 'cross origin';
        const capture = typeof video.captureStream === 'function';
        const report = `source ${route}: ${source}, crossorigin=${video.crossOrigin ?? 'unset'}, ` +
            `captureStream=${capture}, requests=${[...kinds].sort().join(',') || 'none'}, ` +
            `MSE=${document.documentElement?.getAttribute('data-lcm-media') || 'unknown'}`;
        if (diagnosedVideo === video && diagnosis === report) return;
        diagnosedVideo = video;
        diagnosis = report;
        bridge.postMessage(report);
    }
    function resume() {
        if (globalThis.lcEnabled && context && context.state !== 'running') {
            context.resume().catch(() => {});
        }
    }
    function resetStream(track) {
        Object.assign(track, {stream: ++serial, samples: [], pending: 0,
                              hasAudio: false, reported: false, callbacks: 0, outputAt: -Infinity});
    }
    for (const name of ['click', 'touchend', 'pointerup']) {
        document.addEventListener(name, resume, true);
    }
    for (const name of ['seeking', 'emptied']) {
        document.addEventListener(name, event => {
            if (active && active.video === event.target) resetStream(active);
        }, true);
    }

    function attach(video) {
        if (!context) {
            context = new AudioContext({sampleRate: 48000});
            context.onstatechange = () => bridge.postMessage(context.state);
        }
        resume();
        if (context.state !== 'running') return;
        if (context.sampleRate !== 48000) return;
        const processor = context.createScriptProcessor(4096, 2, 2);
        const source = context.createMediaElementSource(video);
        const track = {source, processor, video};
        tracks.set(video, track);
        source.connect(context.destination);
        processor.onaudioprocess = event => {
            if (active !== track) return;
            const input = event.inputBuffer;
            const left = input.getChannelData(0);
            const right = input.getChannelData(1);
            const mono = new Float32Array(input.length);
            for (let i = 0; i < mono.length; i++) mono[i] = (left[i] + right[i]) / 2;
            if (!track.hasAudio && mono.some(x => x !== 0)) {
                track.hasAudio = true;
                bridge.postMessage('PCM received');
            } else if (++track.callbacks === 15 && !track.hasAudio) {
                bridge.postMessage('silent source');
            }
            const stream = track.stream;
            if (track.pending < 3 && track.hasAudio) {
                track.pending++;
                const data = btoa(String.fromCharCode(...new Uint8Array(mono.buffer)));
                bridge.postMessage({stream, data}).then(result => {
                    if (track.stream !== stream || !result) return;
                    const bytes = Uint8Array.from(atob(result), c => c.charCodeAt(0));
                    track.samples.push(...new Float32Array(bytes.buffer));
                    if (track.samples.length > 16384) track.samples.splice(0, track.samples.length - 8192);
                }).catch(() => {}).finally(() => {
                    if (track.stream === stream) track.pending--;
                });
            }
            if (track.samples.length >= input.length) {
                const samples = track.samples.splice(0, input.length);
                event.outputBuffer.getChannelData(0).set(samples);
                event.outputBuffer.getChannelData(1).set(samples);
                track.outputAt = performance.now();
                if (!track.reported) {
                    track.reported = true;
                    bridge.postMessage("output");
                }
            } else {
                event.outputBuffer.getChannelData(0).set(left);
                event.outputBuffer.getChannelData(1).set(right);
            }
        };
        return track;
    }

    globalThis.lcFilter = () => {
        const video = globalThis.lcEnabled && Array.from(document.querySelectorAll('video,audio'))
            .find(v => !v.paused && !v.ended && !v.muted && v.readyState >= 2);
        if (active && (active.video !== video || active.url !== video.currentSrc)) {
            active.stream = null;
            active.source.disconnect();
            active.processor.disconnect();
            active.source.connect(context.destination);
            active = null;
        }
        if (!video) return location.hostname === 'm.youtube.com' ? 'youtube' : 'idle';
        const url = new URL(video.currentSrc || video.src || location.href, location.href);
        inspectSource(video, url);
        // On mobile YouTube, WebKit can route the element through Web Audio
        // while supplying only zeros. Leave the original playback graph intact.
        if (location.hostname === 'm.youtube.com' && url.protocol === 'blob:') {
            return 'youtube';
        }
        if (active) {
            if (performance.now() - active.outputAt < 400) return 'filtered';
            return active.callbacks >= 15 ? 'unavailable' : 'waiting';
        }
        if (url.origin !== location.origin && !video.crossOrigin) return 'cross-origin';
        if (url.pathname.includes('.m3u8')) return 'HLS';
        const track = tracks.get(video) || attach(video);
        if (!track) return context.state;
        context.resume().catch(() => {});
        resetStream(track);
        track.url = video.currentSrc;
        track.source.disconnect();
        track.source.connect(track.processor);
        track.processor.connect(context.destination);
        active = track;
        return context.state;
    };
    return globalThis.lcFilter();
})()
