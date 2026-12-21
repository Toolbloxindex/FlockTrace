/* Synchronized finite recording player. No network access, synthetic trajectories or analytics. */
const Flock = (() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const dataset = JSON.parse($("observations").textContent);
  const examples = dataset.examples;
  const tags = ["A","B","C","D"];
  const colors = ["#ffbc79","#94e5cc","#f4e589","#b7cbff"];
  const state = {index:0, tag:0, position:0, hidden:false, labels:true, density:true, side:false, back:false, zoom:false};
  const models = new Map(), measurements = new Map();
  const fps = 390625 / 8192, sampleRate = 24414.0625;
  let playing = false, animation = 0, audioContext = null, source = null;
  let waveCache = null, loadedPicture = -1;
  const pct = n => (n * 100).toFixed(2) + "%";
  const nfmt = n => n.toLocaleString("en-US");
  const cm = mm => (mm / 10).toFixed(1) + " cm";
  const num = n => String(n).padStart(2, "0");
  const d = (p, q) => Math.sqrt(Radio.d2(p, q));
  const current = () => examples[state.index];
  const middle = r => Math.floor(r.radio.length / 2);
  const isCenter = () => middle(current()) === state.position;
  const pressed = (k,on) => $(k).setAttribute("aria-pressed", String(on));
  function estimate(index, position) {
    const r = examples[index], key = index + "-" + position;
    if (!models.has(r.k)) models.set(r.k, Radio.prepare(dataset.models[r.k]));
    if (!measurements.has(key)) {
      const row = r.radio[position].map((s,tag) => Radio.locate(models.get(r.k), s, tag));
      measurements.set(key,row);
    }
    return measurements.get(key);
  }
  function stageLabels(points, width, height, radius) {
    const used = [], result = [];
    const direction = [[1,-1],[-1,-1],[1,1],[-1,1],[0,-1],[0,1],[1,0],[-1,0]];
    const order = [state.tag,...points.map((_,i)=>i).filter(i=>i!==state.tag)];
    for (const i of order) {
      const [x,y] = points[i];
      let best = null, value = -Infinity;
      for (const sep of [2.4,3.8,5.3,7.1]) for (const [a,b] of direction) {
        const length = Math.hypot(a,b);
        const u = x + a / length * sep * radius, v = y + b / length * sep * radius;
        if (u < radius*1.35 || u > width-radius*1.35 || v < radius*1.35 || v > height-radius*1.35) continue;
        const margin = Math.min(3.2,...used.map(p=>Math.hypot(u-p[0],v-p[1])/radius),
          ...points.map(p=>Math.hypot(u-p[0],v-p[1])/radius));
        const score = Math.min(2.4, margin) - sep * .13 - (margin < 2.25 ? 4 : 0);
        if (score > value) {best=[u,v];value=score;}
      }
      result[i] = best || [x,y];
      used.push(result[i]);
    }
    return result;
  }
  const dot = (p,r,fill,stroke="none",width=0) =>
    '<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+width+'"/>';
  const line = (a,b,color,width,other="") =>
    '<path d="M'+a.join(" ")+' L'+b.join(" ")+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" '+other+'/>';
  function word(p,text,size,fill,weight=500,anchor="middle") {
    return '<text x="'+p[0]+'" y="'+(p[1]+size*.34)+'" fill="'+fill+'" text-anchor="'+anchor+
      '" font-weight="'+weight+'" font-size="'+size+'" font-family="Segoe UI,Arial,sans-serif">'+text+'</text>';
  }
  function cameraMarks(body, h) {
    if (!state.labels || state.hidden) return "";
    const points = body.map(z=>z[2]);
    const placed = stageLabels(points,1982,h,39);
    const sequence = points.map((_,i)=>i).filter(t=>t!==state.tag).concat(state.tag);
    let s = "";
    for(const i of sequence){
      s+='<g data-pick="'+i+'">';
      const on = i===state.tag, c = colors[i], p = points[i], q = placed[i];
      const route = body[i].map(pair=>pair.join(",")).join(" ");
      if(on) {
        s += '<polyline points="'+route+'" stroke="#051e20" fill="none" stroke-opacity=".72" stroke-width="10" stroke-linecap="round"/>';
        s += '<polyline points="'+route+'" stroke="'+c+'" fill="none" stroke-width="5" stroke-linecap="round"/>';
        body[i].forEach(z=>{s+=dot(z,8,c,"#102d2d",3);});
      }
      s += line(p,q,"#06272b",9) + line(p,q,c,4);
      s += dot(p,on?27:21,"none","#08272b",11)+dot(p,on?27:21,"none",c,6);
      s += dot(q,on?40:34,c,"#0b2b2c",6)+word(q,tags[i],on?45:40,"#0a2b2b",700)+'</g>';
    }
    return s;
  }
  function camera(r) {
    const f = state.position, view = state.back ? "back" : "top";
    const h = state.back ? 724 : 1292;
    const frameKey = 100*state.index + f;
    if (loadedPicture!==frameKey) {
      $("video").setAttribute("href","data:image/webp;base64,"+r.media[f]);
      loadedPicture=frameKey;
    }
    let box=[0,0,1982,h];
    if(state.zoom&&!state.hidden){
      const xy=r[view][f][state.tag][2];
      box=[Math.max(0,Math.min(1062,xy[0]-460)),Math.max(0,Math.min(h-600,xy[1]-300)),920,600];
    }
    $("imageView").setAttribute("viewBox",box.join(" "));
    $("video").setAttribute("y",state.back?0:-724);
    // Keep the other camera plane clipped even when the ratio leaves letterboxing.
    $("imageView").style.height = state.back && !state.zoom ? "56.037%" : "100%";
    $("imageView").style.top = state.back && !state.zoom ? "21.9815%" : "0";
    $("imageView").style.visibility = state.hidden ? "hidden" : "visible";
    $("curtain").hidden = !state.hidden;
    $("imageView").setAttribute("aria-hidden",String(state.hidden));
    const markView = cameraMarks(r[view][f],h);
    $("overlay").innerHTML = markView;
    $("viewnote").textContent = state.hidden ? "Visual reference hidden" : state.zoom ? "Tracking camera reference · "+tags[state.tag] : state.labels ? "Camera tracks · Tag "+tags[state.tag]+" highlighted" : "Recorded image · markers off";
    $("imageMeta").textContent=state.back?"Back view":"Top view";
    pressed("above",!state.back);pressed("behind",state.back);pressed("labels",state.labels);pressed("zoom",state.zoom);
    $("zoom").textContent=state.zoom?"Fit all":"Focus";
    for(const k of ["above","behind","labels","zoom"]) $(k).disabled = state.hidden;
  }
  function mapSvg(r, y) {
    const side = state.side;
    const scale=.53;
    const project=p=>[350+(p[0]-660)*scale,219+((side?421:-1270)-p[side?2:1])*scale];
    const g=dataset.models[r.k].nodes;
    const selected=state.tag;
    const prob=y[selected].prob;
    const z=r.xyz[state.position].map(b=>b.map(project));
    const places=y.map(e=>project(e.xyz));
    let s='<rect width="700" height="456" fill="#10292b"/>';
    for(let i=0;i<12;i++){
      const x=350+(100+i*100-660)*scale;
      s+=line([x,32],[x,408],"#294849",1,'stroke-dasharray="3 5"');
    }
    for(let i=0;i<7;i++){
      const v=60+i*53;
      s+=line([34,v],[666,v],"#294849",1,'stroke-dasharray="3 5"');
    }
    s+=word([30,22],side?"X / Z   ·   SIDE VIEW":"X / Y   ·   TOP VIEW",12,"#a2bfba",600,"start");
    s+=line([588,21],[641,21],"#c0d8d1",2)+line([588,17],[588,25],"#c0d8d1",2)+line([641,17],[641,25],"#c0d8d1",2)+word([577,21],"10 cm",12,"#d1e5df",500,"end");
    if(state.density){
      const sorted = Array.from(prob,(_,i)=>i).sort((a,b)=>prob[a]-prob[b]);
      for(const i of sorted){
        const p=project(g[i]), m=prob[i];
        if(m<.001) s+=dot(p,1.35,"#365659");
        else {
          const rad=2+Math.sqrt(m)*28;
          s+='<g opacity="'+(.25+.53*Math.pow(m,.28)).toFixed(3)+'">'+dot(p,rad,"#61dcbc")+'</g>';
        }
      }
    }
    const labels=stageLabels(places,700,400,14);
    if(!state.hidden){
      z.forEach((b,i)=>{
        const t=i===selected, c=t?"#f6fff9":"#c7ddd5";
        if(t){
          s+='<polyline points="'+b.map(p=>p.join(",")).join(" ")+'" stroke="#d8e6e2" fill="none" opacity=".8" stroke-linejoin="round" stroke-width="1.6"/>';
          b.forEach(p=>{s+=dot(p,2.4,"#ecf6e8");});
        }
        s+=line(places[i],b[2],t?"#f0ae66":"#83999a",t?2:1.6,'stroke-dasharray="4 4"');
        s+=dot(b[2],t?10:8,"none","#0b2729",5)+dot(b[2],t?10:8,"none",c,2.4);
      });
    }
    const order=places.map((_,i)=>i).filter(i=>i!==selected).concat(selected);
    for(const i of order){
      const p=places[i], q=labels[i], t=i===selected,b=t?7.2:5.7;
      s+='<g data-pick="'+i+'">'+line(p,q,colors[i],1.2);
      s+='<rect x="'+(p[0]-b)+'" y="'+(p[1]-b)+'" width="'+(2*b)+'" height="'+(2*b)+'" transform="rotate(45 '+p.join(" ")+')" fill="#ffbf6a" stroke="#142b2e" stroke-width="1.8"/>';
      s+=dot(q,t?14.8:12.8,colors[i],"#0b2b2c",2.3)+word(q,tags[i],t?16:14,"#0a2b2b",700)+'</g>';
    }
    const a=y[selected].xyz;
    s+=line([21,409],[679,409],"#385556",1);
    s+=word([28,432],"TAG "+tags[selected]+"     ·     3D ESTIMATE",13,colors[selected],700,"start");
    s+=word([669,432],"x  "+(a[0]/10).toFixed(1)+"       y  "+(a[1]/10).toFixed(1)+"       z  "+(a[2]/10).toFixed(1)+"   cm",15,"#e8f4ec",500,"end");
    return s;
  }
  function renderSurface() {
    const r=current(), f=state.position;
    const y=estimate(state.index, f);
    camera(r);
    $("chart").innerHTML=mapSvg(r,y);
    pressed("plan",!state.side);pressed("side",state.side);pressed("density",state.density);
    $("truthLegend").hidden=state.hidden;$("massLegend").hidden=!state.density;
    $("maskTitle").textContent=state.hidden?"Reveal camera":"Cover camera";
    $("slash").style.display=state.hidden?"none":"";
    pressed("veil",state.hidden);
    $("errorKind").textContent=state.hidden?"Model support within 5 cm":"3D distance to camera reference";
    const errors = y.map((t,i)=>d(t.xyz,r.xyz[f][i][2]));
    const hit=errors.filter(e=>e<=50).length;
    for(let i=0;i<y.length;i++){
      const b=$("taglist").children[i], good=errors[i]<=50;
      b.setAttribute("aria-pressed",String(i===state.tag));
      const val=state.hidden?((100*y[i].support).toFixed(1)+"%"):cm(errors[i]);
      const info=state.hidden?"Model support":good?"Within 5 cm":"Outside 5 cm";
      b.setAttribute("aria-label","Tag "+tags[i]+", "+val+", "+info);
      b.innerHTML='<span class="disc" style="background:'+colors[i]+'">'+tags[i]+'</span><span class="measure'+(!state.hidden&&!good?' fail':'')+'"><b>'+val+'</b><small>'+info+'</small></span>';
    }
    const marker=tags[state.tag], error=errors[state.tag];
    const text=state.hidden ? "The map shows the location estimates alone. Model support can be high even when the bird is far away." :
      hit+" of "+errors.length+" within 5 cm. Tag "+marker+" is "+cm(error)+" from its visual reference."+
      (isCenter()?" The tree estimate was "+cm(d(r.center.forest_peak[state.tag],r.xyz[f][state.tag][2]))+" away.":"");
    $("annotation").textContent=text;
    $("scored").textContent=isCenter()?"Center frame · scored":"Playback frame · unscored";
    $("frame").value=f;
    $("frame").setAttribute("aria-valuetext","Frame "+(f+1)+" of "+r.radio.length+(isCenter()?", scored center":""));
    $("clock").textContent=num(f+1)+" / "+num(r.radio.length);
    $("back").disabled=f===0;$("forward").disabled=f===r.radio.length-1;
    $("middle").disabled=isCenter();
    instrument(r);
  }
  function soundData(r) {
    if (waveCache && waveCache.id===r.id) return waveCache;
    const raw=atob(r.wave.pcm), n=r.wave.n;
    if(raw.length!==10*n)throw new Error("Audio payload size mismatch");
    const channels=Array.from({length:5},()=>new Float32Array(n));
    for(let i=0,k=0;i<n;i++)for(let j=0;j<5;j++,k+=2) {
      const t=raw.charCodeAt(k)+256*raw.charCodeAt(k+1);
      channels[j][i]=(t>=32768?t-65536:t)/32768;
    }
    waveCache={id:r.id,channels};
    return waveCache;
  }
  function waves(r) {
    const data=soundData(r).channels;
    const n=r.wave.n, step=435;
    const selected=Number($("mic").value);
    let s="";
    for(let k=0;k<5;k++){
      const channel=data[k], y=17+k*31;
      const col=k===selected?"#ffbf6a":"#99d6c6";
      s+=word([25,y],"M"+(k+1),13,col,600);
      s+=line([49,y],[484,y],"#3a5857",1);
      let seg="";
      for(let j=0;j<step;j++){
        let lo=0, hi=0;
        for(let i=Math.floor(j*n/step);i<Math.floor((j+1)*n/step);i++){
          lo=Math.min(lo,channel[i]);hi=Math.max(hi,channel[i]);
        }
        seg+="M"+(49+j)+" "+(y-14*hi).toFixed(2)+"V"+(y-14*lo).toFixed(2);
      }
      s+='<path d="'+seg+'" stroke="'+col+'" fill="none" stroke-width="1"/>';
    }
    $("wave").innerHTML=s;
    $("duration").textContent=Math.round(1000*n/sampleRate)+" ms";
  }
  function instrument(r) {
    if(!$("signalDetail").open)return;
    const raw=r.radio[state.position][state.tag];
    $("signalTitle").textContent="Receiver · Tag "+tags[state.tag];
    let a="<table><thead><tr><th>Antenna</th><th>Power</th><th>Angle</th></tr></thead><tbody>";
    for(let j=0;j<4;j++){
      const rad=raw[j]*Math.PI/180;
      a+="<tr><td>"+tags[j]+"</td><td>"+raw[j+4].toFixed(1)+" dBFS</td><td>"+raw[j].toFixed(1)+'° <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">'+dot([10,10],9,"#d4e6dc")+line([10,10],[10+8*Math.cos(rad),10-8*Math.sin(rad)],"#136157",2)+'</svg></td></tr>';
    }
    $("aerial").innerHTML=a+"</tbody></table>";
    let q="<table><thead><tr><th>Tag</th><th>Model</th><th>Camera</th></tr></thead><tbody>";
    r.match.joint.forEach((v,j)=>{
      const actual=r.match.actual[j];
      q+="<tr><td>"+tags[j]+"</td><td"+(!state.hidden&&actual!==v?' class="bad"':"")+">"+(v+1)+"</td><td>"+(state.hidden?"—":actual+1)+"</td></tr>";
    });
    $("matching").innerHTML=q+"</tbody></table>";
    $("fileName").textContent="V33DA · "+r.id+" · "+r.radio.length+" frames · video SHA-256 "+r.digest;
    if(!waveCache || waveCache.id!==r.id) waves(r);
  }
  function stopSound() {
    if(source){source.onended=null;try{source.stop();}catch{}source.disconnect();source=null;}
    $("listen").textContent="Listen";
  }
  let ticket=0;
  async function listen(){
    const token=++ticket;
    if(source){stopSound();return;}
    try{
      stop();
      const AU=window.AudioContext||window.webkitAudioContext;
      if(!AU)throw new Error("Audio unavailable");
      if(!audioContext)audioContext=new AU();
      await audioContext.resume();
      if(token!==ticket)return;
      const wave=soundData(current()).channels[Number($("mic").value)];
      const buffer=audioContext.createBuffer(1,wave.length,24414);
      const samples=buffer.getChannelData(0);
      for(let i=0;i<wave.length;i++)samples[i]=.34*wave[i]*Math.min(1,i/32,(wave.length-1-i)/32);
      const now=audioContext.createBufferSource();
      now.buffer=buffer;
      now.playbackRate.value=Number($("soundRate").value)*sampleRate/24414;
      now.connect(audioContext.destination);
      source=now;$("listen").textContent="Stop sound";
      now.onended=()=>{if(source===now){source=null;now.disconnect();$("listen").textContent="Listen";}};
      now.start();
    }catch{stopSound();$("duration").textContent="Audio unavailable";}
  }
  function stop() {
    playing=false;
    if(animation)cancelAnimationFrame(animation);
    animation=0;
    $("playIcon").textContent="▶";$("playText").textContent="Play";pressed("play",false);
  }
  function move(pos) {
    stop();
    state.position=Math.max(0,Math.min(current().radio.length-1,pos));
    renderSurface();
  }
  function play(){
    if(playing){stop();return;}
    ticket++;stopSound();
    playing=true;
    pressed("play",true);
    $("playIcon").textContent="Ⅱ";$("playText").textContent="Pause";
    const n=current().radio.length, initial=state.position===n-1||isCenter()?0:state.position;
    const t0=performance.now(), speed=Number($("speed").value);
    state.position=initial;
    renderSurface();
    function tick(t){
      if(!playing)return;
      const i=Math.min(n-1,initial+Math.floor(Math.max(0,t-t0)*speed*fps/1000));
      if(i!==state.position){state.position=i;renderSurface();}
      if(i===n-1)stop();else animation=requestAnimationFrame(tick);
    }
    animation=requestAnimationFrame(tick);
  }
  function setExample(index) {
    stop();ticket++;stopSound();
    state.index=(index+examples.length)%examples.length;
    const r=current(), n=r.radio.length;
    state.position=middle(r);state.tag=r.focus;state.zoom=false;
    $("example").value=String(state.index);
    $("counter").textContent=num(state.index+1)+" / "+num(examples.length);
    $("day").textContent="BP0"+r.k+"  ·  "+r.day;
    $("frame").max=n-1;
    $("centerTick").style.left=(middle(r)*100/(n-1))+"%";
    $("taglist").replaceChildren();
    for(let i=0;i<r.radio[0].length;i++){
      const b=document.createElement("button");
      b.className="tag";
      b.addEventListener("click",()=>{state.tag=i;renderSurface();});
      $("taglist").appendChild(b);
    }
    renderSurface();
  }
  function choose(prop,value) {
    state[prop]=value;
    if(prop==="hidden")stop();
    renderSurface();
  }
  const descriptions = {
    forest_peak:"Local mode of 96 randomized trees",
    nearest:"Nearest calibration signal",
    power:"Power alone, matched neural fit",
    phase:"Phase alone, matched neural fit",
    rolled:"Radio shifted by half a date"
  };
  function bars(){
    const m=$("baseline").value;
    $("baselineLabel").innerHTML='<i class="sand"></i>'+descriptions[m];
    $("bars").innerHTML=dataset.stats.map(g=>{
      const a=g.stats.joint.success,b=g.stats[m].success;
      const stripe=(n,style)=>'<div class="stripe '+style+'"><span><i style="width:'+(100*n)+'%"></i></span>'+pct(n)+'</div>';
      return '<div class="barline"><strong>BP0'+g.k+'</strong><div>'+stripe(a,"")+stripe(b,"compare")+'</div></div>';
    }).join("");
    $("compareNote").textContent=m==="forest_peak" ?
      "The neural gains were +6.79, +5.43 and +4.51 percentage points. The 95% recording-level intervals were 5.61–8.11, 4.14–6.72 and 3.20–5.79 points." :
      "Each bar uses the same later-date tag locations. The shift control uses the wrong moment but the correct device. Power and phase use the same fitting budget.";
  }
  function coverage(){
    const which=[10,25,50,75,90,100][Number($("confidence").value)];
    $("portion").textContent=which+"% kept";
    let n=0,hits=0,large=0;
    $("confidenceRows").innerHTML=dataset.stats.map(g=>{
      const a=which===100?g.stats.joint:g.coverage[which];
      n+=a.n;hits+=a.hits;large+=a.large;
      return '<div class="crow"><strong>BP0'+g.k+'</strong><span>'+nfmt(a.hits)+' of '+nfmt(a.n)+' hits</span><b>'+pct(a.success)+'</b></div>';
    }).join("");
    $("confNote").textContent="Of "+nfmt(n)+" retained locations, "+nfmt(hits)+" were within 5 cm and "+nfmt(large)+" missed by over 25 cm. This ranking uses the model’s own support within each flock.";
  }
  function start(){
    for(const [index,r] of examples.entries()){
      const option=document.createElement("option");
      option.value=String(index);option.textContent=r.title;
      $("example").appendChild(option);
    }
    const click=(id,f)=>$(id).addEventListener("click",f);
    click("next",()=>setExample(state.index+1));click("prev",()=>setExample(state.index-1));
    click("above",()=>choose("back",false));click("behind",()=>choose("back",true));
    click("labels",()=>choose("labels",!state.labels));
    click("zoom",()=>choose("zoom",!state.zoom));
    for (const id of ["imageView","chart"]) click(id,event=>{
      const mark=event.target.closest("[data-pick]");
      if(mark)choose("tag",Number(mark.getAttribute("data-pick")));
    });click("plan",()=>choose("side",false));
    click("side",()=>choose("side",true));click("density",()=>choose("density",!state.density));
    click("veil",()=>choose("hidden",!state.hidden));click("reveal",()=>choose("hidden",false));
    click("middle",()=>move(middle(current())));click("play",play);
    click("back",()=>move(state.position-1));click("forward",()=>move(state.position+1));
    click("listen",listen);
    $("example").addEventListener("change",()=>setExample(Number($("example").value)));
    $("speed").addEventListener("change",stop);
    $("frame").addEventListener("input",()=>move(Number($("frame").value)));
    $("signalDetail").addEventListener("toggle",()=>{
      if($("signalDetail").open){instrument(current());waves(current());}else{ticket++;stopSound();}
    });
    for(const k of ["mic","soundRate"])$(k).addEventListener("change",()=>{ticket++;stopSound();waves(current());});
    $("confidence").addEventListener("input",coverage);
    $("baseline").addEventListener("change",bars);
    document.addEventListener("keydown",event=>{
      if(event.altKey||event.metaKey||event.ctrlKey||/INPUT|SELECT|BUTTON|SUMMARY|A/.test(event.target.tagName))return;
      if(event.key==="ArrowRight"||event.key==="ArrowLeft"){
        event.preventDefault();move(state.position+(event.key==="ArrowRight"?1:-1));
      }
    });
    document.addEventListener("visibilitychange",()=>{if(document.hidden){stop();ticket++;stopSound();}});
    bars();coverage();setExample(0);
  }
  start();
  return {estimate, mapSvg, cameraMarks, dataset, state, setExample, move, choose};
})();
