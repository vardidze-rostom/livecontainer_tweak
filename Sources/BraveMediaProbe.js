(() => {
    if (location.hostname !== 'm.youtube.com' || globalThis.lcMediaProbe) return;
    globalThis.lcMediaProbe = true;
    const types = new WeakMap();
    const attempted = new WeakSet();
    const init = new WeakMap();
    const publish = status => document.documentElement?.setAttribute('data-lcm-media', status);
    const sources = [globalThis.MediaSource, globalThis.ManagedMediaSource].filter(Boolean);
    const declared = new Set();
    function report(status) {
        if (document.documentElement) publish(status);
        else document.addEventListener('DOMContentLoaded', () => publish(status), {once: true});
    }
    report('probe ready, APIs=' + sources.map(source => source.name).join(','));
    for (const source of sources) {
        const prototype = source.prototype;
        if (typeof prototype.addSourceBuffer !== 'function') continue;
        const add = prototype.addSourceBuffer;
        prototype.addSourceBuffer = function(type) {
            const buffer = add.call(this, type);
            types.set(buffer, type);
            instrument(buffer);
            declared.add(type);
            report([...declared].join(' / '));
            return buffer;
        };
    }
    const patched = new WeakSet();
    function instrument(buffer) {
        const prototype = Object.getPrototypeOf(buffer);
        if (patched.has(prototype)) return;
        patched.add(prototype);
        const append = prototype.appendBuffer;
        prototype.appendBuffer = function(data) {
            const result = append.call(this, data);
            const type = types.get(this);
            if (!(type?.startsWith('audio/mp4') || type?.startsWith('audio/webm')) || attempted.has(this)) return result;
            const bytes = ArrayBuffer.isView(data) ?
                new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
            if (bytes.length < 8 || bytes.length > 4 * 1024 * 1024) return result;
            const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
            let hasInit = false;
            let hasFragment = false;
            if (type.startsWith('audio/webm')) {
                hasInit = view.getUint32(0) === 0x1a45dfa3; // EBML header
                for (let offset = 0; offset + 4 <= bytes.length; offset++) {
                    if (view.getUint32(offset) === 0x1f43b675) { // Cluster
                        hasFragment = true;
                        break;
                    }
                }
            } else {
                for (let offset = 0; offset + 8 <= bytes.length;) {
                    const size = view.getUint32(offset);
                    if (size < 8 || offset + size > bytes.length) break;
                    const kind = view.getUint32(offset + 4);
                    hasInit ||= kind === 0x6d6f6f76; // moov
                    hasFragment ||= kind === 0x6d6f6f66; // moof
                    offset += size;
                }
            }
            if (hasInit && !hasFragment) init.set(this, bytes.slice());
            if (!hasFragment || (!hasInit && !init.has(this))) return result;
            attempted.add(this);
            const header = hasInit ? new Uint8Array() : init.get(this);
            init.delete(this);
            const sample = new Uint8Array(header.length + bytes.length);
            sample.set(header);
            sample.set(bytes, header.length);
            try {
                const context = new OfflineAudioContext(1, 1, 48000);
                context.decodeAudioData(sample.buffer).then(audio => {
                    const signal = audio.getChannelData(0).some(value => value !== 0);
                    publish(type + ' decode=' + (signal ? 'PCM' : 'silent') + ' frames=' + audio.length);
                }).catch(error => publish(type + ' decode=' + error.name));
            } catch (error) {
                publish(type + ' decode=' + error.name);
            }
            return result;
        };
    }
})();
