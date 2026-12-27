// Run with node UniversalBlur/Media.test.cjs
const assert = require('node:assert/strict');
let now = 0;
const element = () => ({
  style:{}, children:[], isConnected:true,
  get childElementCount(){return this.children.length},
  appendChild(child){this.children.push(child);return child},
  remove(){this.previousSibling.nextSibling=null;this.previousSibling=null},
  after(child){this.nextSibling=child;child.previousSibling=this},
  getBoundingClientRect(){return {x:0,left:0,right:400,top:this.y,y:this.y,bottom:this.y+220,width:400,height:220}}
});
const img=Object.assign(element(),{y:200,currentSrc:'example.jpg',complete:true,naturalWidth:800,naturalHeight:440});
const page={images:[img],createElement:element,documentElement:{...element(),y:0,scrollLeft:0,scrollTop:0,clientLeft:0,clientTop:0}};
const env={ubVideo:{isConnected:true,getBoundingClientRect:()=>({left:0,right:400,top:0,bottom:300})}};
require('node:vm').runInNewContext(require('node:fs').readFileSync(__dirname+'/Media.js','utf8'),
  {globalThis:env,innerWidth:400,innerHeight:800,document:page,getComputedStyle:()=>({objectFit:'cover'}),performance:{now:()=>now}});
const api=env.ubMedia;
function scan(){now+=1000;return api.scan()}
const partial=scan();
assert.equal(partial[6],100);
api.photo(partial[0],[[.4,.6,.2,.3]],12,0,img.y);
const mask=img.nextSibling;
assert.ok(mask);
img.y=350;
const full=scan();
assert.equal(full[6],0);
assert.equal(img.nextSibling,mask);
api.photo(full[0],[],12,0,img.y);
assert.equal(img.nextSibling,mask);
img.y=-1300;
scan();
assert.equal(img.nextSibling,null);
img.y=350;
scan();
assert.ok(img.nextSibling);
img.currentSrc='different.jpg';
const changed=scan();
assert.equal(img.nextSibling,null);
api.photo(full[0],[[.4,.6,.2,.3]],12,0,img.y);
assert.equal(img.nextSibling,null);
api.photo(changed[0],[],12,0,img.y);
assert.ok(scan());
const player=env.ubVideo;
api.clearPhotos();
assert.equal(env.ubVideo,player);
api.reset();
assert.equal(env.ubVideo,null);
console.log('Scroll, occlusion, retry and image reuse passed');

// A decoded thumbnail can be processed before scrolling, even if it
// moves between capture and completion. A changed source invalidates it.
page.createElement = tag => tag==='canvas' ? {
  getContext:()=>({drawImage(){}}),
  toDataURL:()=> 'data:image/jpeg;base64,abc'
} : element();
img.y=900;
assert.equal(api.scan(false),null);
const early=scan();
assert.equal(early[8],'abc');
img.y=450;
api.prefetched(early[0],[[.4,.2,.3,.6]],12);
assert.ok(img.nextSibling);
assert.equal(scan(),null);
api.reset();
img.y=850;
const stale=scan();
img.currentSrc='replacement.jpg';
api.prefetched(stale[0],[[.4,.2,.3,.6]],12);
assert.equal(img.nextSibling,null);
page.createElement = tag => tag==='canvas' ? {
  getContext:()=>({drawImage(){}}),
  toDataURL(){throw Error('SecurityError')}
} : element();
assert.equal(scan(),null);
img.y=390;
assert.equal(scan().length,8);
console.log('Preload, source replacement and snapshot fallback passed');

let pixels=new Uint8ClampedArray(16*12*4);
page.createElement=tag=>tag==='canvas' ? {getContext:()=>({
  drawImage(){},getImageData(){return {data:pixels.slice()}}
})} : element();
env.ubVideo=Object.assign(element(),{y:0});
env.ubID=7;
api.checkScene({});
api.video(7,[[.2,.1,.4,.7]],12);
pixels.fill(240,0,200);
api.checkScene({});
assert.ok(env.ubVideo.nextSibling);
assert.equal(env.ubID,7);
pixels.fill(180);
api.checkScene({});
assert.equal(env.ubID,8);
assert.equal(env.ubVideo.nextSibling,null);
api.video(7,[[.2,.1,.4,.7]],12);
assert.equal(env.ubVideo.nextSibling,null);
api.video(8,[[.2,.1,.4,.7]],12);
assert.ok(env.ubVideo.nextSibling);
console.log('Local motion, scene cut and stale video result passed');

// The three mask styles use the same video geometry. Mosaic must use a
// low-resolution canvas, and switching back must remove its pixels.
let drawn;
page.createElement = tag => {
  const child=element();
  Object.defineProperty(child,'firstChild',{get(){return this.children[0]}});
  if (tag==='canvas') {
    child.getContext=()=>({drawImage(...args){drawn=args}});
  }
  const append=child.appendChild;
  child.appendChild=function(node) {
    node.remove=()=>this.children.splice(this.children.indexOf(node),1);
    return append.call(this,node);
  };
  return child;
};
env.ubVideo=Object.assign(element(),{y:0,videoWidth:800,videoHeight:440});
env.ubID=9;
api.video(9,[[.25,.25,.5,.5]],18,0,0,0);
const tile=env.ubVideo.nextSibling.children[0];
assert.match(tile.style.cssText,/background:#0d0d0d/);
api.video(9,[[.25,.25,.5,.5]],18,0,0,1);
assert.ok(tile.firstChild.width<=16 && tile.firstChild.height<=8);
assert.deepEqual(drawn.slice(1,5),[200,110,400,220]);
api.video(9,[[.25,.25,.5,.5]],18,0,0,2);
assert.match(tile.style.cssText,/backdrop-filter:blur\(18px\)/);
assert.equal(tile.children.length,0);
console.log('Solid, mosaic and strong mask switching passed');
