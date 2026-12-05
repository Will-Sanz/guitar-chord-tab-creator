'use strict';
(() => {
  const get = id => document.getElementById(id);
  const studio = get('live-studio');
  if (!studio) return;
  const video = get('live-video'), surface = get('live-surface'), region = get('live-region');
  const source = document.createElement('canvas');
  const reader = source.getContext('2d', {willReadFrequently: true});
  const chordPicker = get('live-chords');
  const controls = [...chordPicker.querySelectorAll('button[data-chord]')];
  const shell = surface.contains(video) ? surface : video.parentElement;
  const callPanel = get('live-call').parentElement;
  callPanel.setAttribute('aria-atomic','true');
  const reset = get('live-select-region');
  const names = {C:'C major', D:'D major', E:'E major', Em:'E minor', G:'G major'};
  const fingers = {C:'032010', D:'000132', E:'023100', Em:'023000', G:'210003'};
  const strings = ['E','A','D','G','B','e'];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let clips = [], shapes = {}, suggested, roi, clip, mediaRequest, mediaURL, classifier, opening;
  let version = 0, selection = 0, busy = false, pendingStill = false, stopped = false;
  let callback = null, lastStart = -Infinity, lastTime = -Infinity, gesture;
  let studioVisible = false;
  const statusNode = get('live-status');
  let manualSelection = false, hovering = false, rotationTimer;
  const status = message => { if (statusNode.textContent !== message) statusNode.textContent = message; };

  function canRotate() {
    const focused = document.activeElement;
    const keyboardFocus = focused!==studio && studio.contains(focused) && focused.matches(':focus-visible');
    return !reduced.matches && !controls[0].disabled && studioVisible && !document.hidden &&
      !hovering && !keyboardFocus && !gesture && video.paused;
  }

  function scheduleRotation() {
    clearTimeout(rotationTimer);
    if (!canRotate()) return;
    rotationTimer = setTimeout(() => {
      if (!canRotate()) return;
      const active = controls.findIndex(button => button.getAttribute('aria-pressed') === 'true');
      select(controls[(active + 1) % controls.length]);
    }, 4000);
  }

  function syncAnnouncements() {
    const mode = manualSelection || reduced.matches ? 'polite' : 'off';
    callPanel.setAttribute('aria-live', video.paused ? mode : 'off');
    statusNode.setAttribute('aria-live', mode);
  }

  function clearCall() {
    get('live-call').textContent = '—';
    get('live-time').textContent = '';
  }
  function svgNode(tag, attributes, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function drawShape(chord, pattern) {
    const name = names[chord] || chord, target = get('live-shape');
    const digits = String(pattern || '').replace(/\s/g,'');
    get('live-shape-name').textContent = name;
    target.replaceChildren();
    if (!/^[x0-4]{6}$/.test(digits)) {
      get('live-shape-text').textContent = 'Reference fingering unavailable.';
      return;
    }
    get('live-shape-text').textContent = 'Low E to high E: ' + [...digits].map(v => v==='x'?'muted':v==='0'?'open':v).join(' · ');
    const diagram = svgNode('svg',{viewBox:'0 0 222 197',role:'img',
      'aria-label':name+' reference fingering. '+get('live-shape-text').textContent});
    const board = svgNode('g',{class:'shape-board',fill:'none',stroke:'currentColor'});
    for (let n=0; n<=4; n++) {
      board.append(svgNode('line',{x1:28,x2:193,y1:39+n*30,y2:39+n*30,
        class:n===0?'shape-nut':'shape-fret','stroke-width':n===0?4:1.2}));
    }
    for (let i=0; i<6; i++) {
      const x=28+i*33;
      board.append(svgNode('line',{x1:x,x2:x,y1:39,y2:159,class:'shape-string','stroke-width':2-i*.17}));
    }
    diagram.append(board);
    [...digits].forEach((value,i) => {
      const x=28+i*33;
      diagram.append(svgNode('text',{x,y:184,'text-anchor':'middle',fill:'currentColor',
        'font-size':14,class:'shape-string-name'},strings[i]));
      if (value==='x' || value==='0') {
        diagram.append(svgNode('text',{x,y:28,'text-anchor':'middle',fill:'currentColor',
          'font-size':18,class:'shape-marker'},value==='x'?'×':'○'));
        return;
      }
      const y=39+(Number(value)-.5)*30;
      const mark=svgNode('g',{class:'shape-finger'});
      mark.append(svgNode('circle',{cx:x,cy:y,r:11,fill:'var(--studio-dot, #ff865e)'}));
      const finger=fingers[chord]?.[i];
      if (finger) mark.append(svgNode('text',{x,y:y+4,'text-anchor':'middle',
        'font-size':13,'font-weight':700,fill:'#191a17',class:'shape-finger-number'},finger));
      diagram.append(mark);
      if (!reduced.matches && mark.animate) mark.animate([{opacity:0,transform:'translateY(-8px)'},{opacity:1,transform:'translateY(0)'}],
        {duration:275,delay:i*32,fill:'backwards',easing:'ease-out'});
    });
    target.append(diagram);
  }

  function validRegion(box) {
    return Array.isArray(box) && box.length===4 && box.every(v=>Number.isFinite(v)&&v>=0&&v<=1) &&
      box[2]-box[0]>=.035 && box[3]-box[1]>=.035;
  }
  function contentRect() {
    const bounds=video.getBoundingClientRect();
    if (!video.videoWidth || !video.videoHeight || !bounds.width || !bounds.height) return null;
    const fit=getComputedStyle(video).objectFit;
    const scale=(fit==='cover'?Math.max:Math.min)(bounds.width/video.videoWidth,bounds.height/video.videoHeight);
    const width=fit==='fill'?bounds.width:video.videoWidth*scale;
    const height=fit==='fill'?bounds.height:video.videoHeight*scale;
    return {left:bounds.left+(bounds.width-width)/2,top:bounds.top+(bounds.height-height)/2,width,height};
  }
  function paintRegion(box=roi) {
    const frame=contentRect();
    region.hidden=!frame || !box;
    if (region.hidden) return;
    const overlay=surface.getBoundingClientRect();
    Object.assign(region.style,{left:(frame.left-overlay.left+box[0]*frame.width)+'px',
      top:(frame.top-overlay.top+box[1]*frame.height)+'px',width:((box[2]-box[0])*frame.width)+'px',
      height:((box[3]-box[1])*frame.height)+'px'});
  }
  const clamp = n => Math.max(0,Math.min(1,n));
  function point(event) {
    const frame=contentRect();
    return frame && [clamp((event.clientX-frame.left)/frame.width),clamp((event.clientY-frame.top)/frame.height)];
  }
  function setRegion(box, animate=false) {
    manualSelection = true;
    syncAnnouncements();
    scheduleRotation();
    roi=box.slice(); version++; lastStart=lastTime=-Infinity; clearCall(); paintRegion();
    if (animate && !reduced.matches && region.animate) region.animate([{opacity:.25},{opacity:1}],{duration:230});
    stopped=false;
    if (video.readyState>=2) sample(video.currentTime,performance.now(),true);
  }

  function nextFrame() {
    if (callback!==null || video.paused || video.ended || !clip || stopped) return;
    const step=(now,details) => {
      callback=null;
      if (!video.seeking) sample(details?.mediaTime ?? video.currentTime,now);
      nextFrame();
    };
    callback=video.requestVideoFrameCallback ? video.requestVideoFrameCallback(step) : requestAnimationFrame(step);
  }
  function cancelFrame() {
    if (callback===null) return;
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(callback);
    else cancelAnimationFrame(callback);
    callback=null;
  }
  function openClassifier() {
    if (opening) return;
    if (!window.tabAPI?.openLiveClassifier) {
      stopped=true; status('The visual model is unavailable. You can still play the recording.'); return;
    }
    status('Loading the visual model…');
    opening=window.tabAPI.openLiveClassifier(studio.dataset.modelManifest || '/model.json')
      .then(fn=>{classifier=fn; if (clip && video.readyState>=2) sample(video.currentTime,performance.now(),true);})
      .catch(()=>{if (clip) { stopped=true; status('The model could not load. Select the region again to retry.'); }})
      .finally(()=>{opening=undefined;});
  }
  async function sample(seconds, now, force=false) {
    if (!studioVisible || document.hidden || !clip || !roi || video.readyState<2 || video.seeking || stopped) return;
    if (!classifier) {openClassifier(); return;}
    if (busy) {if (force) pendingStill=true; return;}
    if (!force && (now-lastStart<200 || Math.abs(seconds-lastTime)<.001)) return;
    const id=version, w=video.videoWidth, h=video.videoHeight;
    const x=Math.floor(roi[0]*w), y=Math.floor(roi[1]*h);
    const width=Math.floor(roi[2]*w)-x, height=Math.floor(roi[3]*h)-y;
    if (width<1 || height<1) return;
    busy=true; lastStart=now; lastTime=seconds;
    try {
      if (source.width!==width) source.width=width;
      if (source.height!==height) source.height=height;
      reader.drawImage(video,x,y,width,height,0,0,width,height);
      const rgba=reader.getImageData(0,0,width,height).data;
      const answer=await classifier(rgba,width,height);
      if (id!==version) return;
      get('live-call').textContent=answer.chord==='unknown'?'Unsure':answer.chord;
      get('live-time').textContent=seconds.toFixed(2)+' s';
      status('');
    } catch {
      if (id===version) {stopped=true;clearCall();status('Frame inference failed. Select the region again to retry.');}
    } finally {
      busy=false;
      if (pendingStill) {pendingStill=false; sample(video.currentTime,performance.now(),true);}
    }
  }

  let defaultRegion;
  async function select(button, manual=false) {
    const chord=button.dataset.chord, id=++selection;
    manualSelection=manual;
    version++; stopped=false; pendingStill=false; lastStart=lastTime=-Infinity; gesture=undefined;
    mediaRequest?.abort(); cancelFrame(); video.pause(); video.removeAttribute('src');
    video.removeAttribute('poster'); video.replaceChildren(); video.load();
    if (mediaURL) URL.revokeObjectURL(mediaURL);
    mediaURL=undefined;
    controls.forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
    syncAnnouncements();
    scheduleRotation();
    clip=clips.find(c=>button.dataset.clip?c.id===button.dataset.clip:c.truth===chord);
    suggested=clip && (validRegion(clip.roi)?clip.roi:defaultRegion);
    roi=suggested?.slice(); paintRegion(); clearCall();
    drawShape(chord,shapes[chord] || clip?.fingering || (chord==='E'?'022100':''));
    const title=get('live-clip-title');
    if (title) title.textContent=clip ? (clip.title || names[chord]) : names[chord]+' reference';
    reset.disabled=true;
    if (!clip) {status('Reference shape only. A matching recording is unavailable.'); return;}
    status('Preparing the recording…');
    if (clip.poster) video.poster=clip.poster;
    if (clip.captions) {
      const track=document.createElement('track');
      Object.assign(track,{kind:'captions',label:'English',srclang:'en',src:clip.captions});
      video.append(track);
    }
    const request=new AbortController(); mediaRequest=request;
    try {
      const response=await fetch(clip.video,{signal:request.signal});
      if (!response.ok) throw Error('Recording unavailable');
      const blob=await response.blob();
      if (id!==selection) return;
      mediaURL=URL.createObjectURL(blob);video.src=mediaURL;video.load();
    } catch {
      if (!request.signal.aborted && id===selection) {
        clip=null;reset.disabled=true;
        status('The recording could not load. Choose a chord to try again.');
      }
    }
  }
  video.addEventListener('loadedmetadata',()=>paintRegion());
  video.addEventListener('loadeddata',()=>{
    if (!clip) return;
    reset.disabled=false;
    status('Recording ready. Play the clip to follow the prediction.');
    paintRegion();
    // With a poster, some decoders expose dimensions before the first drawable
    // frame. Seek into the take so a paused opening measures actual image pixels.
    if (video.currentTime<.001 && video.duration>.2) {video.currentTime=.2;return;}
    sample(video.currentTime,performance.now(),true);
  });
  video.addEventListener('play',()=>{
    manualSelection=true;
    syncAnnouncements();scheduleRotation();nextFrame();
  });
  video.addEventListener('pause',()=>{
    syncAnnouncements();scheduleRotation();cancelFrame();
    if (!video.seeking && !video.ended) sample(video.currentTime,performance.now(),true);
  });
  video.addEventListener('ended',scheduleRotation);
  video.addEventListener('seeking',()=>{version++;clearCall();lastTime=lastStart=-Infinity;});
  video.addEventListener('seeked',()=>{sample(video.currentTime,performance.now(),true);nextFrame();});
  video.addEventListener('error',()=>{
    if (!clip || !video.getAttribute('src')) return;
    reset.disabled=true;
    clearCall();status('This browser could not decode the recording.');
  });
  for (const control of [chordPicker, video, reset]) {
    control.addEventListener('pointerenter',event=>{
      if (event.pointerType==='mouse') {hovering=true;scheduleRotation();}
    });
    control.addEventListener('pointerleave',event=>{
      if (event.pointerType==='mouse') {hovering=false;scheduleRotation();}
    });
  }
  studio.addEventListener('focusin',scheduleRotation);
  studio.addEventListener('focusout',()=>queueMicrotask(scheduleRotation));
  reduced.addEventListener('change',()=>{syncAnnouncements();scheduleRotation();});
  reset.addEventListener('click',()=>{if(suggested) {setRegion(suggested,true);nextFrame();}});
  const arrowDelta={ArrowLeft:[-.04,0],ArrowRight:[.04,0],ArrowUp:[0,-.04],ArrowDown:[0,.04]};
  reset.setAttribute('aria-description','Arrow keys move the crop. Hold Shift and use the arrows to resize it.');
  reset.title='Arrow keys move the crop. Shift and arrow keys resize it.';
  reset.addEventListener('keydown',event=>{
    const delta=arrowDelta[event.key];
    if (!roi || !delta) return;
    event.preventDefault();
    const [dx,dy]=delta, [l,t,r,b]=roi;
    if (event.shiftKey) setRegion([l,t,Math.min(1,Math.max(l+.035,r+dx)),Math.min(1,Math.max(t+.035,b+dy))],true);
    else {
      const x=Math.max(-l,Math.min(1-r,dx)),y=Math.max(-t,Math.min(1-b,dy));
      setRegion([l+x,t+y,r+x,b+y],true);
    }
    nextFrame();
  });

  shell.addEventListener('pointerdown',event=>{
    if (!roi || (event.button!==0 && event.pointerType!=='touch') || event.target.closest('button,a,input')) return;
    const frame=video.getBoundingClientRect();
    if (event.clientY>frame.bottom-42 || event.clientY<frame.top) return;
    const start=point(event);if (!start) return;
    gesture={start,id:event.pointerId};shell.setPointerCapture(event.pointerId);
    scheduleRotation();
  });
  shell.addEventListener('pointerup',event=>{
    if (!gesture || gesture.id!==event.pointerId) return;
    const [ax,ay]=gesture.start; gesture=undefined;
    const end=point(event);if (!end) {scheduleRotation();return;}
    const [bx,by]=end, drag=[Math.min(ax,bx),Math.min(ay,by),Math.max(ax,bx),Math.max(ay,by)];
    if (validRegion(drag)) {setRegion(drag,true);nextFrame();return;}
    const width=suggested[2]-suggested[0], height=suggested[3]-suggested[1];
    const x=Math.max(0,Math.min(1-width,bx-width/2)), y=Math.max(0,Math.min(1-height,by-height/2));
    setRegion([x,y,x+width,y+height],true);nextFrame();
  });
  shell.addEventListener('pointercancel',()=>{gesture=undefined;paintRegion();scheduleRotation();});
  shell.addEventListener('pointermove',event=>{
    if (!gesture || !roi || gesture.id!==event.pointerId) return;
    const end=point(event);if (!end) return;
    const [x,y]=gesture.start,box=[Math.min(x,end[0]),Math.min(y,end[1]),Math.max(x,end[0]),Math.max(y,end[1])];
    if (validRegion(box)) paintRegion(box);
  });
  if ('ResizeObserver' in window) new ResizeObserver(()=>paintRegion()).observe(video);
  else window.addEventListener('resize',()=>paintRegion());
  document.addEventListener('visibilitychange',()=>{
    scheduleRotation();
    if (document.hidden) video.pause();
    else if (video.paused) sample(video.currentTime,performance.now(),true);
  });
  function updateStudioVisibility(visible) {
    if (studioVisible===visible) return;
    studioVisible=visible;
    scheduleRotation();
    if (!studioVisible) video.pause();
    else if (video.paused) sample(video.currentTime,performance.now(),true);
  }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry])=>updateStudioVisibility(entry.intersectionRatio>=.15),
      {threshold:.15}).observe(studio);
  } else {
    const checkVisibility=()=>{
      const {top,bottom,height}=studio.getBoundingClientRect();
      updateStudioVisibility(height>0 && Math.min(bottom,window.innerHeight)-Math.max(top,0)>=height*.15);
    };
    window.addEventListener('scroll',checkVisibility,{passive:true});
    window.addEventListener('resize',checkVisibility);
    checkVisibility();
  }
  window.addEventListener('pagehide',event=>{
    clearTimeout(rotationTimer);
    if (event.persisted) return;
    version++;selection++;mediaRequest?.abort();cancelFrame();if(mediaURL) URL.revokeObjectURL(mediaURL);
  });
  window.addEventListener('pageshow',event=>{if (event.persisted) scheduleRotation();});
  async function init() {
    const config=window.tabAPI?.config ? window.tabAPI.config() : fetch('/api/config').then(r=>r.json());
    const [manifest,settings]=await Promise.all([fetch('/demo-media/manifest.json').then(r=>{
      if (!r.ok) throw Error();return r.json();
    }),config.catch(()=>({}))]);
    clips=[...(manifest.studioClips||[]),...manifest.clips];
    shapes=settings.fingerings || {};
    defaultRegion=validRegion(manifest.model?.roi)?manifest.model.roi:[0,0,1,1];
    for (const button of controls) {
      button.disabled=false;button.addEventListener('click',()=>select(button,true));
    }
    const initial=controls.find(b=>b.getAttribute('aria-pressed')==='true') || controls[0];
    if (initial) select(initial);
  }
  init().catch(()=>status('The studio recordings could not load. Reload to try again.'));
})();
