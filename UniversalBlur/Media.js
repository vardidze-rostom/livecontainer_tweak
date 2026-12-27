// Runs in WKContentWorld.defaultClientWorld. The page never receives frame data.
(() => {
  if (globalThis.ubMedia) return;
  const photos = new Map();
  // Store normalized geometry only. Keep nearby masks attached while scrolling.
  const cache = new Map();
  let next = 1, movie;
  function keyFor(node, r) {
    return [node.currentSrc || node.src, Math.round(100*r.width/r.height), getComputedStyle(node).objectFit].join('|');
  }
  function remember(entry) {
    if (!entry.boxes.length || entry.key.length>2048) return;
    cache.delete(entry.key);
    cache.set(entry.key, {boxes:entry.boxes, radius:entry.radius, style:entry.style, full:entry.full});
    if (cache.size>96) cache.delete(cache.keys().next().value);
  }
  function merge(old, fresh) {
    const result = old.slice();
    for (const box of fresh) {
      const [x,y,w,h]=box;
      const i=result.findIndex(([a,b,c,d]) => {
        const area=Math.max(0,Math.min(x+w,a+c)-Math.max(x,a))*Math.max(0,Math.min(y+h,b+d)-Math.max(y,b));
        return area > .55*Math.min(w*h,c*d);
      });
      if (i<0) result.push(box);
      else if (w*h>result[i][2]*result[i][3]) result[i]=box;
    }
    return result;
  }
  function clear(entry) {
    entry?.mask?.remove();
  }
  function paint(entry, boxes, radius, maskStyle=2) {
    const node = entry.node;
    if (!node.isConnected || !boxes.length) { clear(entry); return; }
    const mask = entry.mask ??= document.createElement('div');
    mask.style.position = 'absolute'; mask.style.pointerEvents = 'none';
    if (node.nextSibling !== mask) node.after(mask);
    const rect = node.getBoundingClientRect();
    const parent = mask.offsetParent || document.documentElement;
    const origin = parent.getBoundingClientRect();
    const style = getComputedStyle(node);
    const w = node.videoWidth || rect.width, h = node.videoHeight || rect.height;
    const scale = (style.objectFit === 'cover' ? Math.max : Math.min)(rect.width/w, rect.height/h);
    const width = style.objectFit === 'fill' ? rect.width : w*scale;
    const height = style.objectFit === 'fill' ? rect.height : h*scale;
    mask.style.cssText = 'position:absolute;pointer-events:none;overflow:hidden;background:none;margin:0;padding:0;' +
      'left:' + (rect.left-origin.left+parent.scrollLeft-parent.clientLeft) + 'px;top:' +
      (rect.top-origin.top+parent.scrollTop-parent.clientTop) + 'px;width:' + rect.width +
      'px;height:' + rect.height + 'px;border-radius:' + style.borderRadius + ';z-index:' + style.zIndex;
    while (mask.childElementCount > boxes.length) mask.lastChild.remove();
    boxes.forEach(([x,y,a,b], i) => {
      const tile = mask.children[i] || mask.appendChild(document.createElement('div'));
      const blur = 'blur(' + radius + 'px)';
      tile.style.cssText = 'position:absolute;pointer-events:none;border-radius:8px;left:' +
        ((rect.width-width)/2+x*width) + 'px;top:' + ((rect.height-height)/2+y*height) +
        'px;width:' + a*width + 'px;height:' + b*height +
        'px;overflow:hidden;' + (maskStyle===2 ? 'backdrop-filter:' + blur + ';-webkit-backdrop-filter:' + blur : 'background:#0d0d0d');
      if (maskStyle!==1) {
        tile.firstChild?.remove();
        return;
      }
      const canvas = tile.firstChild || tile.appendChild(document.createElement('canvas'));
      const block = Math.max(12, Math.min(a*width,b*height)/8);
      canvas.width = Math.max(1,Math.round(a*width/block));
      canvas.height = Math.max(1,Math.round(b*height/block));
      canvas.style.cssText = 'width:100%;height:100%;image-rendering:pixelated;display:block';
      const nw=node.videoWidth || node.naturalWidth, nh=node.videoHeight || node.naturalHeight;
      try {
        if (!nw || !nh) return;
        const imageScale = (style.objectFit==='cover' ? Math.max : Math.min)(width/nw,height/nh);
        const sourceWidth = style.objectFit==='fill' ? width : nw*imageScale;
        const sourceHeight = style.objectFit==='fill' ? height : nh*imageScale;
        canvas.getContext('2d').drawImage(node,
          (x*width-(width-sourceWidth)/2)*nw/sourceWidth,
          (y*height-(height-sourceHeight)/2)*nh/sourceHeight,
          a*width*nw/sourceWidth,b*height*nh/sourceHeight,0,0,canvas.width,canvas.height);
      } catch { /* The opaque tile covers unavailable source pixels. */ }
    });
  }
  // Detect cuts before sending the JPEG to Vision. A new ID invalidates
  // both pending results and the native tracker, even on the same player.
  let probe, previous, previousID;
  globalThis.ubMedia = {
    checkScene(canvas) {
      if (!probe) {
        const sample=document.createElement('canvas');
        sample.width=16; sample.height=12;
        probe=sample.getContext('2d',{willReadFrequently:true});
      }
      let pixels;
      try {
        probe.drawImage(canvas,0,0,16,12);
        pixels=probe.getImageData(0,0,16,12).data;
      } catch {
        // A cross-origin video can taint the canvas for later clips.
        previous=probe=null;
        return;
      }
      if (previous && previousID===globalThis.ubID) {
        let changed=0, total=0;
        for (let i=0;i<pixels.length;i+=4) {
          const delta=(Math.abs(pixels[i]-previous[i])+Math.abs(pixels[i+1]-previous[i+1])+
            Math.abs(pixels[i+2]-previous[i+2]))/3;
          if (delta>28) changed++;
          total+=delta;
        }
        if (changed>110 && total>192*36) {
          this.clearVideo();
          globalThis.ubID++;
        }
      }
      previous=pixels;
      previousID=globalThis.ubID;
    },
    video(id, boxes, radius, x, y, maskStyle=2) {
      const node = globalThis.ubVideo;
      if (id !== globalThis.ubID || !node) return;
      if (movie?.node !== node) { clear(movie); movie = {node}; }
      paint(movie, boxes, radius, maskStyle);
    },
    clearVideo() { clear(movie); movie = null; },
    clearPhotos() {
      photos.forEach(clear); photos.clear(); cache.clear();
    },
    reset() {
      this.clearVideo();
      this.clearPhotos();
      previous=probe=null;
      globalThis.ubVideo = null;
      globalThis.ubCanvas = null;
    },
    scan(prefetch=true) {
      const now=performance.now();
      const player=globalThis.ubVideo?.isConnected ? globalThis.ubVideo.getBoundingClientRect() : null;
      let pick=null, priority=0, nextPhoto;
      for (const [node,entry] of photos) {
        const r=node.getBoundingClientRect();
        if (!node.isConnected || keyFor(node,r)!==entry.key ||
            r.bottom < -innerHeight || r.top > 2*innerHeight) {
          clear(entry); photos.delete(node);
        }
      }
      for (const node of document.images) {
        if (!node.complete || node.naturalWidth<32 || node.naturalHeight<32) continue;
        const r=node.getBoundingClientRect();
        if (r.width<28 || r.height<28 || r.right<12 || r.left>innerWidth-12 ||
            r.bottom<-.65*innerHeight || r.top>1.65*innerHeight || getComputedStyle(node).visibility==='hidden') continue;
        let entry=photos.get(node);
        if (!entry) {
          const key=keyFor(node,r);
          entry={node,key,id:next++,boxes:[],attempts:0,...cache.get(key)};
          photos.set(node,entry);
        }
        if (entry.boxes.length && (entry.mask?.previousSibling!==node ||
            entry.width!==r.width || entry.height!==r.height)) {
          paint(entry,entry.boxes,entry.radius,entry.style);
          entry.width=r.width; entry.height=r.height;
        }
        if (entry.full || now<entry.retry) continue;
        if (r.bottom<=0 || r.top>=innerHeight) {
          if (prefetch && !nextPhoto && !entry.tried && r.width>=90 && r.height>=80)
            nextPhoto={entry,r};
          continue;
        }
        // Don't classify a sticky player as part of the thumbnail underneath.
        let top=Math.max(0,r.top),bottom=Math.min(innerHeight,r.bottom);
        if (player && player.right>r.left && player.left<r.right &&
            player.bottom>top && player.top<bottom) {
          if (player.top-top>bottom-player.bottom) bottom=player.top;
          else top=player.bottom;
        }
        const fraction=(bottom-top)/r.height;
        if (fraction<.32 || bottom-top<20) continue;
        if (entry.fraction && fraction<entry.fraction+.10 && fraction<.97) continue;
        const score=Math.min(innerWidth,r.width)*(bottom-top)*fraction/(1+entry.attempts);
        if (score>priority) {
          priority=score;
          pick=[entry.id,r.x,r.y,r.width,r.height,innerWidth,top-r.top,bottom-top];
          entry.sample=fraction;
        }
      }
      // Only already decoded, canvas-readable pixels. Never fetch the URL.
      if (!pick && nextPhoto) {
        const {entry,r}=nextPhoto;
        entry.tried=true;
        const node=entry.node, style=getComputedStyle(node);
        if (!['cover','contain','fill'].includes(style.objectFit) ||
            (style.objectPosition && style.objectPosition!=='50% 50%')) return null;
        try {
          const c=document.createElement('canvas');
          const scale=Math.min(1,448/Math.max(r.width,r.height));
          c.width=Math.round(r.width*scale); c.height=Math.round(r.height*scale);
          const k=(style.objectFit==='cover'?Math.max:Math.min)(c.width/node.naturalWidth,c.height/node.naturalHeight);
          const w=style.objectFit==='fill'?c.width:k*node.naturalWidth;
          const h=style.objectFit==='fill'?c.height:k*node.naturalHeight;
          c.getContext('2d').drawImage(node,(c.width-w)/2,(c.height-h)/2,w,h);
          const jpeg=c.toDataURL('image/jpeg',.88).split(',')[1];
          if (jpeg) return [entry.id,r.x,r.y,r.width,r.height,innerWidth,0,r.height,jpeg];
        } catch { /* Cross-origin images use visible snapshots instead. */ }
      }
      if (pick) {
        for (const entry of photos.values()) if (entry.id===pick[0]) entry.retry=now+350;
      }
      return pick;
    },
    prefetched(id, boxes, radius, x, y, maskStyle=2) {
      for (const entry of photos.values()) {
        if (entry.id!==id || !boxes.length) continue;
        const r=entry.node.getBoundingClientRect();
        entry.sample=1;
        this.photo(id,boxes,radius,r.x,r.y,maskStyle);
        return;
      }
    },
    photo(id, boxes, radius, x, y, maskStyle=2) {
      for (const entry of photos.values()) {
        if (entry.id!==id) continue;
        const r=entry.node.getBoundingClientRect();
        if (!entry.node.isConnected || keyFor(entry.node,r)!==entry.key ||
            Math.abs(r.x-x)>3 || Math.abs(r.y-y)>3) return;
        entry.attempts++;
        entry.fraction=entry.sample;
        entry.boxes=merge(entry.boxes,boxes);
        entry.radius=radius;
        entry.style=maskStyle;
        entry.full=entry.sample>=.97 && (boxes.length>0 || entry.attempts>=3);
        entry.retry=performance.now()+(entry.full ? 0 : entry.sample<.97 ? 120 : 850*entry.attempts);
        if (entry.boxes.length) {
          paint(entry,entry.boxes,radius,maskStyle);
          entry.width=r.width; entry.height=r.height;
          remember(entry);
        }
        return;
      }
    }
  };
})();
