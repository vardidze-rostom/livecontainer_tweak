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
api.reset();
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
