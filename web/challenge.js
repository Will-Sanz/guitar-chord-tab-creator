'use strict';
(() => {
  const byId = id => document.getElementById(id);
  const measurement = byId('study-score');
  if (measurement) fetch('/study.json').then(r=>{if(!r.ok)throw Error();return r.json();}).then(data=>{
    measurement.replaceChildren();
    const line=document.createElement('p'),number=document.createElement('strong'),caption=document.createElement('p');
    number.className='score-number';number.textContent=data.score;
    line.append(number,document.createTextNode(` ${data.measure}`));caption.className='study-caption';caption.textContent=data.context;
    measurement.append(line,caption);
    const breakdown=byId('test-breakdown');
    if (breakdown && data.chords) {
      const table=document.createElement('table'),head=table.createTHead().insertRow(),body=table.createTBody();
      const caption=table.createCaption();caption.id='test-breakdown-caption';caption.textContent='Correct calls per chord on the same six performances';
      for (const name of ['Chord','Website','Ten-chord model']) {const th=document.createElement('th');th.scope='col';th.textContent=name;head.append(th);}
      for (const [name,[correct,total]] of Object.entries(data.chords)) {
        const row=body.insertRow(),th=document.createElement('th');th.scope='row';th.textContent=name;row.append(th);
        row.insertCell().textContent=`${correct} / ${total}`;
        const other=data.challengerChords[name];row.insertCell().textContent=`${other[0]} / ${other[1]}`;
      }
      byId('test-breakdown-table').append(table);breakdown.hidden=false;
    }
    const review = byId('player-review');
    if (review && data.confirmationPlayers) {
      const select = byId('review-player');
      for (const name of Object.keys(data.confirmationPlayers)) select.add(new Option(name, name));
      function showPlayer() {
        const performances = data.confirmationPlayers[select.value];
        const body = byId('player-calls');
        body.replaceChildren();
        let websiteHits = 0, classifierHits = 0;
        for (const [chord, website, candidate] of performances) {
          const row = body.insertRow(), played = document.createElement('th');
          played.scope = 'row'; played.textContent = chord; row.append(played);
          for (const called of [website, candidate]) {
            const cell = row.insertCell();
            cell.textContent = called === 'unknown' ? 'Unknown' : called;
            if (called === chord) {
              cell.className = 'matching-call';
              cell.append(document.createTextNode(' ✓'));
              cell.setAttribute('aria-label', `${called}, correct`);
            }
          }
          websiteHits += Number(website === chord);
          classifierHits += Number(candidate === chord);
        }
        byId('player-score').textContent = `${select.value} · Website ${websiteHits} of ${performances.length} · New classifier ${classifierHits} of ${performances.length}`;
      }
      select.addEventListener('change', showPlayer);
      showPlayer();
      review.hidden = false;
    }
  }).catch(()=>{
    const fallback = document.createElement('a');
    fallback.href = '/research.html#confirmation';
    fallback.textContent = 'Read the later test results';
    measurement.replaceChildren('Study summary unavailable. ', fallback);
  });
  if (!byId('quiz-video')) return;
  const video = byId('quiz-video');
  const mediaStatus = byId('quiz-media-status');
  const reveal = byId('reveal');
  const fullName = {G:'G major',C:'C major',D:'D major',A:'A major',E:'E major',Em:'E minor',Am:'A minor',Dm:'D minor',F:'F major',Bm:'B minor',unknown:'Unknown'};
  const answers = new Map();
  let takes = [], index = 0, guess, showCrop = false, roi, modelCaption = 'Website model';
  let movieRequest, movieURL;
  const create = (tag, text, className) => {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    if (className) el.className = className;
    return el;
  };
  const makeButton = (text, fn) => {
    const b = create('button', text);
    b.type = 'button'; b.addEventListener('click', fn);
    return b;
  };
  function drawScore() {
    let human = 0, model = 0, guessed = 0;
    for (const take of takes) {
      if (!answers.has(take.id)) continue;
      const answer = answers.get(take.id);
      if (answer) { guessed++; human += Number(answer === take.truth); }
      model += Number(take.websiteHold === take.truth);
    }
    const total = answers.size;
    const humanScore=guessed ? `Your guesses ${human}/${guessed}` : 'No guesses entered';
    byId('scoreboard').textContent = total ? `${total} of ${takes.length} revealed · ${humanScore} · Model ${model}/${total}` : '0 of 5 takes revealed';
    byId('restart').disabled = !total;
  }
  function renderAnswer() {
    const take = takes[index];
    const result = byId('quiz-result');
    result.hidden = !answers.has(take.id);
    byId('quiz-pick').hidden = !result.hidden;
    if (result.hidden) return;
    const answer = answers.get(take.id);
    byId('quiz-outcome').textContent = !answer ? 'Take revealed' : answer === take.truth ? 'Correct guess' : 'Incorrect guess';
    const cards = byId('quiz-cards'); cards.replaceChildren();
    const predictionLabel = modelCaption === 'Website model' ? 'Model prediction' : 'Recorded model prediction';
    for (const [label, chord] of [['Played', take.truth], ['Your guess', answer], [predictionLabel, take.websiteHold]]) {
      const row = create('div');
      row.append(create('dt', label), create('dd', chord ? fullName[chord] || chord : 'Skipped', 'answer-value'));
      cards.append(row);
    }
    const frames = byId('frame-calls'); frames.replaceChildren();
    for (const frame of take.frames) {
      const b = makeButton(`${frame.time.toFixed(1)}s · ${frame.website}`, () => { video.pause(); video.currentTime = frame.time; });
      b.setAttribute('aria-label', `Seek to ${frame.time.toFixed(1)} seconds. Model predicted ${fullName[frame.website]}.`);
      frames.append(b);
    }
  }
  function paintGuesses() {
    const take = takes[index];
    for (const button of byId('guesses').children) {
      button.setAttribute('aria-pressed', String(button.dataset.chord === guess));
      button.disabled = answers.has(take.id);
    }
    reveal.textContent = guess ? 'Reveal the answer' : 'Reveal without a guess';
  }
  function showMediaError() {
    mediaStatus.hidden = false;
    mediaStatus.textContent = 'The clip could not load. Choose another take or open the fingering clue.';
  }
  video.addEventListener('error', () => {
    if (video.hasAttribute('src')) showMediaError();
  });
  function choose(i) {
    index = i;
    const take = takes[i];
    guess = answers.get(take.id);
    mediaStatus.hidden = true;
    mediaStatus.textContent = '';
    movieRequest?.abort();
    const request = new AbortController(); movieRequest=request;
    video.pause(); video.removeAttribute('src'); video.replaceChildren(); video.poster = take.poster;video.load();
    if (movieURL) {URL.revokeObjectURL(movieURL); movieURL=undefined;}
    const track = document.createElement('track');
    track.kind='captions'; track.label='English'; track.srclang='en'; track.src=take.captions;
    video.append(track);
    // Each short recording is below 1 MB. A blob supports frame seeking even on an
    // offline class server that serves files without HTTP byte ranges.
    fetch(take.video,{signal:request.signal}).then(res=>{
      if (!res.ok) throw Error('Clip unavailable');
      return res.blob();
    }).then(blob=>{
      if (request!==movieRequest) return;
      movieURL=URL.createObjectURL(blob);video.src=movieURL;video.load();
    }).catch(()=>{
      if (!request.signal.aborted) showMediaError();
    });
    byId('take-name').textContent = take.title;
    byId('clue-text').textContent = `One common fingering from the lowest string to the highest is ${take.fingering}. Zero means open. An x marks a muted string.`;
    document.querySelector('.clue').open = false;
    document.querySelector('.frame-details').open = false;
    for (const [n, el] of Array.from(byId('take-buttons').children).entries()) el.setAttribute('aria-pressed', String(n===i));
    reveal.disabled = answers.has(take.id);
    byId('quiz-status').textContent = '';
    paintGuesses(); renderAnswer(); drawScore();
  }
  byId('roi-toggle').addEventListener('click', () => {
    if (!roi) return;
    showCrop = !showCrop;
    byId('quiz-crop').hidden=!showCrop;
    byId('roi-toggle').setAttribute('aria-pressed', String(showCrop));
    byId('roi-toggle').textContent = showCrop ? 'Hide hand crop' : 'Show hand crop';
  });
  reveal.addEventListener('click', () => {
    const take=takes[index]; if (!take || answers.has(take.id)) return;
    answers.set(take.id, guess || null);
    reveal.disabled = true;
    paintGuesses(); renderAnswer(); drawScore();
    byId('quiz-outcome').focus();
  });
  byId('next-take').addEventListener('click', () => {
    let next=(index+1)%takes.length;
    if (answers.size<takes.length) while (answers.has(takes[next].id)) next=(next+1)%takes.length;
    choose(next); byId('take-buttons').children[next].focus();
  });
  byId('restart').addEventListener('click', () => { answers.clear(); choose(0); byId('take-buttons').firstElementChild.focus(); });
  async function load() {
    const response=await fetch('/demo-media/manifest.json');
    if (!response.ok) throw Error('Recordings unavailable');
    const manifest=await response.json();
    takes=manifest.clips;
    if (!Array.isArray(takes) || !takes.length) throw Error('No recordings');
    const selectors=byId('take-buttons');
    for (const [i,take] of takes.entries()) {
      const b=makeButton(String(i+1).padStart(2,'0'), () => choose(i));
      b.setAttribute('aria-label', 'Play '+take.title); selectors.append(b);
    }
    roi=manifest.model.roi;
    const overlay=byId('quiz-crop');
    Object.assign(overlay.style,{left:roi[0]*100+'%',top:roi[1]*100+'%',width:(roi[2]-roi[0])*100+'%',height:(roi[3]-roi[1])*100+'%'});
    let vocab=['G','C','D','A','E','Em','Am','Dm','F'];
    try {
      const res=await fetch('/model.json');
      if (res.ok) {
        const info=await res.json();
        if (info.onnx_sha256!==manifest.model.website.sha256) modelCaption='Recorded model';
        vocab=info.labels.filter(c=>c!=='unknown');
      }
    } catch { /* Saved audience examples also work in the local Python application. */ }
    for (const c of vocab) {
      const button=makeButton(c, () => { guess=c; paintGuesses(); byId('quiz-status').textContent=`Your guess is ${fullName[c] || c}.`; });
      button.dataset.chord=c;button.setAttribute('aria-label',fullName[c] || c); byId('guesses').append(button);
    }
    const requested=new URLSearchParams(location.search).get('take');
    const found=takes.findIndex(take=>take.id===requested);
    choose(found<0 ? takes.length-1 : found);
  }
  load().catch(() => { byId('quiz-status').textContent='The recorded clips could not load. Reload this page to try again.'; });
})();
