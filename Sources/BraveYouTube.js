(() => {
    if (location.hostname !== 'm.youtube.com') return 'other';
    if (globalThis.lcYouTube) return globalThis.lcYouTube(globalThis.lcYouTubeEnabled === true);

    function send(message) {
        const handler = globalThis.webkit?.messageHandlers?.lcYouTubeAudio;
        return handler ? handler.postMessage(message) : Promise.resolve(null);
    }
    const sources = new Map();
    const media = new WeakMap();
    const buffers = new WeakMap();
    const instrumented = new WeakSet();
    const decoder = new OfflineAudioContext(1, 1, 48000);
    let context;
    let enabled = false;
    let heartbeat;
    let active;
    let playing;
    let processing = false;
    let reported;
    let volumeBeforeMute;
    let leaving;
    let background = false;
    let priorSession;
    let lastResume = -Infinity;
    function playbackSession(on) {
        const session = globalThis.navigator?.audioSession;
        if (!session) return;
        try {
            if (on && priorSession === undefined) {
                priorSession = session.type;
                session.type = 'playback';
            } else if (!on && priorSession !== undefined) {
                if (session.type === 'playback') session.type = priorSession;
                priorSession = undefined;
            }
        } catch { priorSession = undefined; }
    }
    globalThis.lcYouTubeBackground = on => {
        background = on === 2;
        if (background) {
            if (leaving) recoverTransitionPause(leaving.video);
            return;
        }
        leaving = undefined;
        if (on && enabled && playing && active && !active.video.paused) {
            leaving = {video: active.video, url: active.url, until: performance.now() + 1500};
            send('leaving ' + active.video.currentTime.toFixed(2)).catch(() => {});
        }
    };
    function recoverTransitionPause(video) {
        if (!leaving || leaving.video !== video || !background || !video.paused) return;
        const request = leaving;
        leaving = undefined;
        if (!enabled || video.currentSrc !== request.url || video.ended || video.seeking ||
            performance.now() > request.until) return;
        video.play().then(() => {
            send('resumed ' + video.currentTime.toFixed(2)).catch(() => {});
            tick();
        }).catch(() => status('background paused'));
    }

    function status(value) {
        if (value !== reported) {
            reported = value;
            send(value).catch(() => {});
        }
    }

    function getTrack(source) {
        if (!media.has(source)) media.set(source, {segments: []});
        return media.get(source);
    }

    const createURL = URL.createObjectURL;
    URL.createObjectURL = function(object) {
        const url = createURL.call(this, object);
        if ([globalThis.ManagedMediaSource, globalThis.MediaSource].some(type => type && object instanceof type)) {
            sources.set(url, getTrack(object));
            if (sources.size > 12) sources.delete(sources.keys().next().value);
        }
        return url;
    };

    // WebM integers use a leading marker to encode their byte length.
    function readSize(bytes, offset) {
        const first = bytes[offset];
        if (!first) return null;
        let marker = 128;
        let width = 1;
        while (!(first & marker)) { marker >>= 1; width++; }
        if (offset + width > bytes.length) return null;
        let value = first & (marker - 1);
        let unknown = value === marker - 1;
        for (let i = 1; i < width; i++) {
            value = value * 256 + bytes[offset + i];
            unknown &&= bytes[offset + i] === 255;
        }
        return {value, width, unknown};
    }

    function readClusterTime(bytes, offset) {
        const size = readSize(bytes, offset + 4);
        if (!size) return null;
        let position = offset + 4 + size.width;
        const end = Math.min(bytes.length, position + size.value);
        while (position + 2 <= end) {
            const id = readSize(bytes, position);
            if (!id) break;
            const size = readSize(bytes, position + id.width);
            if (!size) break;
            const payload = position + id.width + size.width;
            if (size.value > end - payload) break;
            if (bytes[position] === 0xe7 && size.value <= 6) {
                let time = 0;
                for (let i = 0; i < size.value; i++) time = time * 256 + bytes[payload + i];
                return {seconds: time / 1000, payload, length: size.value};
            }
            position = payload + size.value;
        }
        return null;
    }

    function clusterOffset(bytes, start) {
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        for (let i = start; i + 4 <= bytes.length; i++) {
            if (view.getUint32(i) === 0x1f43b675) return i;
        }
        return -1;
    }

    // A cluster ID can straddle two appendBuffer calls.
    function trailingPrefix(bytes, start, id) {
        for (let n = Math.min(3, bytes.length - start); n > 0; n--) {
            if (id.slice(0, n).every((byte, i) => bytes[bytes.length - n + i] === byte))
                return bytes.slice(-n);
        }
        return null;
    }

    function join(first, second) {
        const bytes = new Uint8Array(first.length + second.length);
        bytes.set(first);
        bytes.set(second, first.length);
        return bytes;
    }

    function record(buffer, data) {
        const track = buffers.get(buffer);
        if (!track || buffer.mode !== 'segments') return;
        const incoming = ArrayBuffer.isView(data) ?
            new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
        if (!incoming.length || incoming.length > 1024 * 1024) return;
        const isHeader = bytes => bytes.length >= 4 &&
            new DataView(bytes.buffer, bytes.byteOffset).getUint32(0) === 0x1a45dfa3;
        let bytes = track.remainder && !isHeader(incoming) && track.offset === buffer.timestampOffset ?
            join(track.remainder, incoming) : incoming;
        track.remainder = null;
        track.offset = buffer.timestampOffset;
        if (bytes.length > 1024 * 1024) return;
        let start = clusterOffset(bytes, 0);
        if (isHeader(bytes) || track.readingHeader) {
            track.readingHeader = start < 0;
            if (track.readingHeader) {
                track.remainder = bytes.slice();
                return;
            }
            track.header = bytes.slice(0, start);
        }
        if (!track.header) {
            track.remainder = trailingPrefix(bytes, 0, [0x1a, 0x45, 0xdf, 0xa3]);
            return;
        }
        let consumed = 0;
        while (start >= 0) {
            const size = readSize(bytes, start + 4);
            const end = size && !size.unknown ? start + 4 + size.width + size.value :
                clusterOffset(bytes, start + 4);
            if (!size || end < 0 || end > bytes.length) {
                track.remainder = bytes.slice(start);
                break;
            }
            const timestamp = readClusterTime(bytes, start);
            const time = timestamp?.seconds + track.offset;
            if (Number.isFinite(time) && !track.segments.some(segment => segment.start === time)) {
                const cluster = bytes.slice(start, end);
                // Decode each cluster from zero. Keep its original timestamp for scheduling.
                cluster.fill(0, timestamp.payload - start, timestamp.payload - start + timestamp.length);
                track.segments.push({start: time, bytes: cluster, header: track.header});
                if (track.segments.length > 24) track.segments.shift();
            }
            consumed = end;
            start = clusterOffset(bytes, end);
        }
        track.remainder ??= trailingPrefix(bytes, consumed, [0x1f, 0x43, 0xb6, 0x75]);
    }

    for (const Source of new Set([globalThis.ManagedMediaSource, globalThis.MediaSource])) {
        if (!Source || typeof Source.prototype.addSourceBuffer !== 'function') continue;
        const add = Source.prototype.addSourceBuffer;
        Source.prototype.addSourceBuffer = function(type) {
            const buffer = add.call(this, type);
            if (type.startsWith('audio/webm') && type.includes('opus')) {
                const track = getTrack(this);
                track.supported = true;
                buffers.set(buffer, track);
                const prototype = Object.getPrototypeOf(buffer);
                if (!instrumented.has(prototype)) {
                    instrumented.add(prototype);
                    const append = prototype.appendBuffer;
                    prototype.appendBuffer = function(data) {
                        const result = append.call(this, data);
                        try { record(this, data); } catch {}
                        return result;
                    };
                }
            }
            return buffer;
        };
    }

    function base64(bytes) {
        let binary = '';
        for (let offset = 0; offset < bytes.length; offset += 16384) {
            binary += String.fromCharCode(...bytes.subarray(offset, offset + 16384));
        }
        return btoa(binary);
    }

    async function decode(segment) {
        const container = join(segment.header, segment.bytes);
        const audio = await decoder.decodeAudioData(container.buffer);
        if (audio.length > 960000) throw Error('segment duration ' + audio.duration.toFixed(2));
        const mono = audio.getChannelData(0).slice();
        if (audio.numberOfChannels > 1) {
            const right = audio.getChannelData(1);
            for (let i = 0; i < mono.length; i++) mono[i] = (mono[i] + right[i]) / 2;
        }
        segment.parts = [];
        for (let offset = 0; offset < mono.length; offset += 96000) {
            const pcm = mono.slice(offset, offset + 96000);
            segment.parts.push({start: segment.start + offset / 48000, pcm, duration: pcm.length / 48000});
        }
    }

    async function filter(part) {
        const bytes = new Uint8Array(part.pcm.buffer);
        const result = await send({data: base64(bytes)});
        if (!result && (part.retries ?? 0) < 3) {
            part.retries = (part.retries ?? 0) + 1;
            part.retryAt = performance.now() + 100 * part.retries;
            return;
        }
        if (!result) throw Error('filter unavailable');
        const decoded = Uint8Array.from(atob(result), char => char.charCodeAt(0));
        const samples = new Float32Array(decoded.buffer);
        if (samples.length !== part.pcm.length) throw Error('incomplete filter output');
        part.audio = new AudioBuffer({numberOfChannels: 1, length: samples.length, sampleRate: 48000});
        part.audio.copyToChannel(samples, 0);
        delete part.pcm;
    }

    async function prepare(track, item, operation) {
        processing = true;
        try {
            await operation(item);
        } catch (error) {
            item.failed = true;
            status('segment: ' + (error.message || error.name).slice(0, 43));
        } finally {
            processing = false;
            if (active?.track === track) tick();
            else delete item.parts;
        }
    }

    function stop(restore = true) {
        if (playing) {
            for (const item of playing.nodes) try { item.node.stop(); } catch {}
            playing = undefined;
        }
        if (restore && active && volumeBeforeMute !== undefined) {
            active.video.muted = volumeBeforeMute;
            volumeBeforeMute = undefined;
        }
    }

    function visibleVideo() {
        return [...document.querySelectorAll('video')].filter(video => {
            if (video.paused || video.ended || video.seeking || video.readyState < 3) return false;
            const rect = video.getBoundingClientRect();
            return rect.width > 0 && rect.height > 0 && rect.top < innerHeight && rect.bottom > 0 &&
                rect.left < innerWidth && rect.right > 0;
        }).sort((a, b) => visibleHeight(b) - visibleHeight(a))[0];
    }

    function visibleHeight(video) {
        const rect = video.getBoundingClientRect();
        return Math.min(innerHeight, rect.bottom) - Math.max(0, rect.top);
    }

    function tick() {
        if (!enabled) return;
        // Background pages may lose layout. Only follow the already playing
        // element, never start another video or resume a user pause.
        const video = background || document.hidden ? active?.video : visibleVideo();
        if ((background || document.hidden || leaving) && (!video || video.paused || video.ended || video.seeking)) {
            stop();
            return;
        }
        const url = video?.currentSrc;
        const track = (video?.srcObject && media.get(video.srcObject)) || sources.get(url);
        if (active && (active.video !== video || active.url !== url || active.track !== track)) {
            stop();
            if (active.track) {
                for (const segment of active.track.segments) delete segment.parts;
            }
            active = undefined;
        }
        if (!video || !track?.supported || (document.hidden && !active)) {
            status(video && url?.startsWith('blob:') ? 'waiting for source' : 'idle');
            return;
        }
        active ??= {video, url, track};
        playbackSession(true);
        if (!context) context = new AudioContext({sampleRate: 48000});
        const time = video.currentTime;
        const rate = video.playbackRate;
        const clusters = track.segments.filter(segment => !segment.failed).sort((a, b) => a.start - b.start);
        for (const cluster of clusters) {
            if (cluster.parts && (cluster.start > time + 8 || cluster.start + 20 < time))
                delete cluster.parts;
        }
        const segments = clusters.flatMap(cluster => cluster.parts || []);
        if (!processing) {
            const atTime = clusters.findLast(cluster => cluster.start <= time && cluster.start >= time - 20);
            const pending = segments.find(part => part.pcm && !part.failed && !(part.retryAt > performance.now()) &&
                part.start + part.duration > time && part.start <= time + 8);
            const upcoming = clusters.find(cluster => !cluster.parts && cluster.start > time && cluster.start <= time + 8);
            if (atTime && !atTime.parts) prepare(track, atTime, decode);
            else if (pending) prepare(track, pending, filter);
            else if (upcoming) prepare(track, upcoming, decode);
        }
        if (context.state !== 'running' || rate <= 0 || (video.muted && volumeBeforeMute === undefined)) {
            stop();
            if (background && context.state === 'interrupted' && performance.now() - lastResume > 3000) {
                lastResume = performance.now();
                context.resume().then(tick).catch(() => {});
            }
            status(video.muted && volumeBeforeMute === undefined ? 'site muted' : 'context ' + context.state);
            return;
        }
        const now = context.currentTime;
        if (playing && (playing.rate !== rate ||
            Math.abs(playing.time + (now - playing.clock) * rate - time) > 0.18)) stop();
        if (playing) playing.nodes = playing.nodes.filter(item => item.end > now);
        const segment = segments.findLast(item => item.audio && item.start <= time &&
            item.start + item.audio.duration > time + 0.02);
        if (!segment && !playing?.nodes.length) {
            stop();
            status('buffering filtered audio');
            return;
        }
        playing ??= {time, clock: now, rate, nodes: []};
        const {nodes} = playing;
        for (const item of segments) {
            if (!item.audio || item.start > time + (background || document.hidden ? 5 : 0.5) || item.start + item.audio.duration <= time + 0.02) continue;
            if (nodes.some(entry => entry.segment === item)) continue;
            const when = Math.max(now, playing.clock + (item.start - playing.time) / rate, nodes.at(-1)?.end ?? now);
            const offset = Math.max(0, playing.time + (when - playing.clock) * rate - item.start);
            if (offset >= item.audio.duration) continue;
            const node = context.createBufferSource();
            node.buffer = item.audio;
            node.playbackRate.value = rate;
            node.connect(context.destination);
            node.onended = () => node.disconnect();
            node.start(when, offset);
            nodes.push({node, segment: item, end: when + (item.audio.duration - offset) / rate});
        }
        if (nodes.some(item => item.end > now)) {
            volumeBeforeMute ??= video.muted;
            video.muted = true;
            const route = location.pathname.startsWith('/shorts/') ? 'shorts' : 'watch';
            if (!active.lastReport || active.lastReport !== reported) {
                send(`sync ${route} video=${time.toFixed(2)} start=${nodes[0].segment.start.toFixed(2)}`).catch(() => {});
            }
            if (background && (!active.progress || time > active.progress + 10)) {
                active.progress = time;
                send('background progress ' + time.toFixed(2)).catch(() => {});
            }
            status((background || document.hidden ? 'background filtered ' : 'filtered ') + route);
            active.lastReport = reported;
        } else {
            stop();
            status('buffering filtered audio');
        }
    }

    for (const event of ['pause', 'seeking', 'waiting', 'ended', 'emptied', 'ratechange']) {
        document.addEventListener(event, e => {
            if (active?.video !== e.target) return;
            stop();
            status(event);
            if (event === 'pause') recoverTransitionPause(e.target);
            else leaving = undefined;
        }, true);
    }
    for (const event of ['click', 'touchend', 'pointerup']) {
        document.addEventListener(event, () => {
            if (!context) context = new AudioContext({sampleRate: 48000});
            if (context.state !== 'running') context.resume().then(tick).catch(() => {});
        }, true);
    }
    document.addEventListener('visibilitychange', tick);

    globalThis.lcYouTube = on => {
        if (enabled !== on) {
            enabled = on;
            if (on) {
                heartbeat = setInterval(tick, 50);
                tick();
            } else {
                leaving = undefined;
                playbackSession(false);
                background = false;
                clearInterval(heartbeat);
                if (active?.track) for (const segment of active.track.segments) delete segment.parts;
                stop();
                active = undefined;
                status('off');
            }
        }
        return reported || 'idle';
    };
    return globalThis.lcYouTube(globalThis.lcYouTubeEnabled === true);
})()
