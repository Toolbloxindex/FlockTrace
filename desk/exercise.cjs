/* Run the portable model and UI logic with Node. No browser or network calls. */
"use strict";
const vm = require("node:vm"), fs = require("node:fs"), assert = require("node:assert/strict"), path = require("node:path"), crypto = require("node:crypto");
const base = path.dirname(__dirname);
const html = fs.readFileSync(path.join(base,"FlockTrace.html"),"utf8");
const note = JSON.parse(fs.readFileSync(path.join(__dirname,"viewer.json")));
assert.equal(crypto.createHash("sha256").update(html).digest("hex"),note.html);
const payload = html.split('<script type="application/json" id="observations">')[1].split("</script>")[0];
const script = html.split("<script>")[1].split("</script>")[0];
const refs = JSON.parse(fs.readFileSync(path.join(__dirname,"replay.json")));
assert(!/<(img|link|script|source)[^>]+(href|src)="https?:/i.test(html));
assert(!/\b(fetch|XMLHttpRequest|WebSocket|eval)\s*\(/.test(script));
let taps=0, renders=0;
class Element {
  constructor(tagName,id){
    this.tagName=tagName.toUpperCase(); this.id=id;this.style={};this.children=[];
    this.hidden=false;this.open=false;this.attributes={};this.events={};this.disabled=false;
    this.textContent="";this.innerHTML="";this.value="";
  }
  appendChild(q){this.children.push(q);return q;}
  replaceChildren(...items){this.children=items;}
  setAttribute(k,v){this.attributes[k]=String(v);}
  addEventListener(k,f){(this.events[k]??=[]).push(f);}
  fire(k,event={}){taps++;let f=this.events[k];assert(f,k+" event on "+this.id);return f[0](event);}
}
const dom={};
for(const m of html.split('<script type="application/json"')[0].matchAll(/<([a-zA-Z0-9]+)\b[^>]*\sid="([A-Za-z0-9_-]+)"/g)){
  assert(!dom[m[2]],"duplicate ID");dom[m[2]]=new Element(m[1],m[2]);
}
dom.observations=new Element("script","observations");
dom.observations.textContent=payload;
const el=id=>{assert(dom[id],"no such element "+id);return dom[id];};
const click=id=>el(id).fire("click");
const set=(key,v,event="change")=>{el(key).value=String(v);return el(key).fire(event);};
const document=new Element("document");document.getElementById=el;document.createElement=k=>new Element(k);
for(const [id,value] of Object.entries({speed:"0.125",mic:"0",soundRate:"0.25",baseline:"forest_peak",confidence:"1"}))el(id).value=value;
let audioCalls=0,numSamples=0;
class AudioContext{
  async resume(){}
  createBuffer(c,n,rate){assert.equal(c,1);assert.equal(rate,24414);numSamples=n;return {getChannelData(){return new Float32Array(n);}};}
  createBufferSource(){return {connect(){},disconnect(){},stop(){},start(){audioCalls++;},playbackRate:{value:0}};}
}
let raf=null,timer=0;
const ctx=vm.createContext({document,window:{AudioContext},atob:s=>Buffer.from(s,"base64").toString("binary"),performance:{now:()=>timer},requestAnimationFrame:f=>{raf=f;return 1;},cancelAnimationFrame:()=>{raf=null;}});
vm.runInContext(script+"\nglobalThis.testing={Flock,Radio};",ctx,{timeout:15000});
const {Flock,Radio}=ctx.testing;
const events=Flock.dataset.examples;
assert.equal(events.length,9);assert.equal(el("example").children.length,9);
assert.equal(el("frame").max,15);assert.equal(el("frame").value,8);
const score={frames:0,locations:0,centers:0,svg:0,top:0,wrong:0,maxDrift:0,peakGap:0};
function verify(){
  const q=Flock.state;
  const entry=events[q.index];
  const center=q.position===Math.floor(entry.radio.length/2);
  assert.equal(el("middle").disabled,center);
  assert.equal(el("frame").value,q.position);
  assert.equal(el("back").disabled,q.position===0);
  assert.equal(el("forward").disabled,q.position+1===entry.radio.length);
  assert.equal(el("taglist").children.length,entry.radio[q.position].length);
  assert.equal(el("taglist").children[q.tag].attributes["aria-pressed"],"true");
  for(const key of ["chart","overlay","aerial","matching","wave","bars","confidenceRows"]){
    assert(!/NaN|undefined|Infinity/.test(el(key).innerHTML),key+" invalid");score.svg++;
  }
  assert.equal(el("video").attributes.href,"data:image/webp;base64,"+entry.media[q.position]);
  assert(el("chart").innerHTML.includes("TAG "+"ABCD"[q.tag]));
  assert.equal(el("truthLegend").hidden,q.hidden);
  assert.equal(el("curtain").hidden,!q.hidden);
  if(q.hidden){assert.equal(el("overlay").innerHTML,"");assert(!el("annotation").textContent.includes("from its visual reference"));}
  if(!q.hidden&&q.labels)assert(el("overlay").innerHTML.includes("polyline"));
  renders++;
}
async function run(){
  verify();
  for(let i=0;i<events.length;i++){
    const r=events[i], pos=refs[i];
    assert.equal(pos.id,r.id);
    set("example",i);
    const mid=Math.floor(r.radio.length/2);
    assert.equal(Flock.state.position,mid);
    if(!r.match.joint.every((v,j)=>v===r.match.actual[j]))score.wrong++;
    el("signalDetail").open=true;el("signalDetail").fire("toggle");
    for(let j=0;j<r.radio.length;j++){
      set("frame",j,"input");verify();score.frames++;
      const got=Flock.estimate(i,j);
      for(let k=0;k<got.length;k++){
        const v=got[k];
        score.locations++;
        const err=Math.sqrt(Radio.d2(v.xyz,pos.estimate[j][k]));
        assert(err<.00001,"double replay "+err);
        score.maxDrift=Math.max(score.maxDrift,err);
        assert(Math.abs(v.prob.reduce((x,y)=>x+y,0)-1)<1e-10);
        assert(v.support>=0 && v.support<=1.00000000001);
        el("taglist").children[k].fire("click");verify();
        if(j===mid){
          const dx=Math.sqrt(Radio.d2(v.xyz,r.center.joint[k]));
          score.centers++;score.peakGap=Math.max(score.peakGap,dx);
          assert(dx<.001,"archived point "+dx);
          assert(Math.abs(v.support-r.center.confidence[k])<.0001);
          if(Math.sqrt(Radio.d2(v.xyz,r.xyz[j][k][2]))<=50)score.top++;
        }
      }
      click("behind");click("side");verify();
      click("above");click("plan");verify();
    }
    for(const id of ["middle","zoom","labels","labels","behind","above","zoom","back","forward","density","density","veil","reveal"]){click(id);verify();}
    for(const key of ["imageView","chart"]){
      el(key).fire("click",{target:{closest:()=>({getAttribute:()=>"1"})}});
      assert.equal(Flock.state.tag,1);verify();
    }
    for(let j=0;j<5;j++){
      set("mic",j);await click("listen");assert.equal(numSamples,r.wave.n);assert.equal(el("listen").textContent,"Stop sound");
      await click("listen");assert.equal(el("listen").textContent,"Listen");
    }
    el("signalDetail").open=false;el("signalDetail").fire("toggle");
    set("speed",.125);click("play");assert(raf);timer+=6000;raf(timer);assert.equal(el("play").attributes["aria-pressed"],"false");
    assert.equal(Flock.state.position,r.radio.length-1);
    click("next");click("prev");assert.equal(Flock.state.index,i);verify();
    if(process.argv.includes("--figures")){
      const out=path.join(base,"cache","diagram-checks");fs.mkdirSync(out,{recursive:true});
      const save=(tag,w,h,data)=>fs.writeFileSync(path.join(out,tag+"-"+i+".svg"),'<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'">'+data+'</svg>');
      save("plan",700,456,el("chart").innerHTML);
      save("markers",1982,1292,el("overlay").innerHTML);
    }
  }
  assert.equal(score.frames,93);
  assert.equal(audioCalls,45);
  for(const k of ["forest_peak","nearest","power","phase","rolled"]){set("baseline",k);assert(el("bars").innerHTML.includes("BP05"));verify();}
  for(let i=0;i<=5;i++){set("confidence",i,"input");verify();}
  assert(el("confNote").textContent.includes("49,918"));
  assert(el("confNote").textContent.includes("6,233"));
  assert(score.wrong>0 && score.wrong<events.length && score.centers>score.top);
  console.log("Logic, numerical checks and audio buffer creation. Playback and browser rendering require a browser.");
  console.log(JSON.stringify({taps,renders,audioCalls,...score}));
}
run().catch(e=>{console.error(e.message,e.stack.split("\n").slice(1,4));process.exitCode=1;});
