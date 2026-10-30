const {test} = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const source = fs.readFileSync(__dirname + '/script.js', 'utf8');
function boot(page = 'index.html') {
  const html = fs.readFileSync(__dirname + '/' + page, 'utf8');
  const elements = new Map();
  const element = () => ({style:{}, children:[], textContent:'', innerHTML:'', value:'', width:400, height:400,
    classList:{values:new Set(), add(...s){s.forEach(v=>this.values.add(v));}, remove(...s){s.forEach(v=>this.values.delete(v));},contains(s){return this.values.has(s);},toggle(){}},
    addEventListener(){}, setAttribute(){}, removeAttribute(){}, querySelectorAll(){return [];}, appendChild(c){this.children.push(c);}, getContext(){return {clearRect(){}};}, scrollIntoView(){} });
  for (const [,id] of html.matchAll(/id="([^"]+)"/g)) elements.set(id,element());
  const callbacks=[];
  const context=vm.createContext({console,URL, setTimeout,clearTimeout,performance,requestAnimationFrame(){},
    window:{matchMedia:()=>({matches:true}),addEventListener(){},innerHeight:800},navigator:{},
    document:{getElementById:id=>elements.get(id)||null,querySelectorAll:()=>[],addEventListener:(event,cb)=>{if(event==='DOMContentLoaded')callbacks.push(cb);},documentElement:element(),createElement:element}
  });
  vm.runInContext(source,context);
  callbacks.forEach(cb=>cb());
  return {context,elements,run:code=>vm.runInContext(code,context)};
}
test('guide initializes without analysis controls or optional libraries',()=>boot('guide.html'));
test('home initializes without optional libraries',()=>boot());
test('invalid and oversized uploads are rejected',async()=>{
  const {run}=boot();
  await assert.rejects(run("readPhoto({type:'text/plain',size:100})"),/JPG/);
  await assert.rejects(run("readPhoto({type:'image/jpeg',size:16000000})"),/15 MB/);
});
test('unready camera does not capture a blank photo',()=>{
  const {run,elements}=boot();
  run('capturePhoto()');
  assert.match(elements.get('analysis-status').textContent,/not ready/);
});
test('unsupported camera reports upload alternative',async()=>{
  const {run,elements}=boot(); await run('startCamera()');
  assert.match(elements.get('analysis-status').textContent,/upload/);
});
test('reset invalidates pending work and clears previous results',()=>{
  const {run}=boot();run('analysisResults={psl:8}; activeDetection={}; sideImage={}; resetUpload()');
  assert.equal(run('generation'),1);
  assert.equal(run('analysisResults'),null);assert.equal(run('activeDetection'),null);assert.equal(run('sideImage'),null);
});
test('no face gives an error and no invented score',async()=>{
  const {run,elements}=boot();run('currentImage={}; detectFace=async()=>null');
  await run('analyzePhoto(true)');
  assert.equal(run('analysisResults'),null);
  assert.match(elements.get('analysis-status').textContent,/No clear face/);
  assert.equal(elements.get('loading-overlay').classList.contains('active'),false);
});
test('cancelled inference cannot restore results',async()=>{
  const {run}=boot();run('currentImage={}; let finish; detectFace=()=>new Promise(r=>finish=r); let pending=analyzePhoto(true); resetUpload(); finish(null);');
  await run('pending');assert.equal(run('analysisResults'),null);
});
test('all generated plan entries render without undefined fields',()=>{
  const {run,elements}=boot();
  run('renderGuide(Object.fromEntries(DETAIL_METRICS.map(m=>[m.key,6])))');
  assert.equal(elements.get('guide-grid').children.length,5);
  for(const card of elements.get('guide-grid').children) assert.doesNotMatch(card.innerHTML,/undefined/);
});
test('landmark mapping puts chin and mouth at standard indices',()=>{
  const {run}=boot();run('let mesh=Array.from({length:478},(_,i)=>({x:i,y:i})); let mapped=mapMediaPipeTo68(mesh,1,1).landmarks.positions;');
  assert.equal(run('mapped[8].x'),152);assert.equal(run('mapped[54].x'),291);assert.equal(run('mapped[57].x'),17);
});
test('scoring remains invariant under camera roll',()=>{
  const {run}=boot();
  run(`let points=Array.from({length:68},(_,i)=>({x:50+Math.cos(i)*20,y:60+Math.sin(i)*30}));
    points[0]={x:0,y:50}; points[16]={x:100,y:50}; points[8]={x:50,y:120}; points[19]={x:25,y:20};
    points[27]={x:50,y:30}; points[33]={x:50,y:70}; points[36]={x:20,y:40};points[39]={x:40,y:40};points[42]={x:60,y:40};points[45]={x:80,y:40};
    let base=calculateScores({landmarks:{positions:points}});
    let tilted=calculateScores({landmarks:{positions:points.map(p=>rotatePoint(p,{x:50,y:50},.25))}});`);
  for(const key of Object.keys(run('base'))) assert.ok(Math.abs(run('base')[key]-run('tilted')[key])<1e-8,key);
});
test('HTML local links and anchors resolve with unique IDs',()=>{
  for(const page of ['index.html','guide.html']) {
    const html=fs.readFileSync(__dirname+'/'+page,'utf8');
    const ids=[...html.matchAll(/id="([^"]+)"/g)].map(m=>m[1]);
    assert.equal(ids.length,new Set(ids).size);
    for(const [,href] of html.matchAll(/href="([^"]+)"/g)) {
      if(href.startsWith('#')) assert.ok(ids.includes(href.slice(1)),href);
      else if(!href.startsWith('http')) assert.ok(fs.existsSync(__dirname+'/'+href),href);
    }
  }
});

test('MediaPipe distinguishes no face, multiple faces, and incomplete output',()=>{
  const {run}=boot();
  assert.throws(()=>run('interpretFaceLandmarks([],512,512)'),/No face detected/);
  assert.throws(()=>run('interpretFaceLandmarks([[],[]],512,512)'),/More than one/);
  assert.throws(()=>run('interpretFaceLandmarks([[{x:0,y:0,z:0}]],512,512)'),/incomplete/);
  assert.throws(()=>run('interpretFaceLandmarks([Array.from({length:478},()=>({x:NaN,y:0,z:0}))],512,512)'),/incomplete/);
});
test('MediaPipe retains dense mesh and labels model provenance',()=>{
  const {run}=boot();
  run('let faceMesh=Array.from({length:478},(_,i)=>({x:i/478,y:i/478,z:0})); let result=interpretFaceLandmarks([faceMesh],512,512);');
  assert.equal(run('result.mesh.length'),478);
  assert.equal(run('result.landmarks.positions.length'),68);
  assert.match(run('result.model'),/MediaPipe/);
});
test('unsupported browser gets an actionable model error',async()=>{
  const {run}=boot();
  await assert.rejects(run('detectFace({})'),/browser does not support/);
});
test('cancelling terminates the model worker and rejects pending inference',async()=>{
  const {run}=boot();
  run('let terminated=false; detectorWorker={terminate(){terminated=true;}}; let job=new Promise((resolve,reject)=>detectorRequest={reject,timer:setTimeout(()=>{},10000)}); stopDetector();');
  await assert.rejects(run('job'),/cancelled/);
  assert.equal(run('terminated'),true);
  assert.equal(run('detectorWorker'),null);
  assert.equal(run('detectorRequest'),null);
});
