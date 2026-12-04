/* Capture the real local website for the offline movie without a visible browser. */
const {mkdir,writeFile} = require("node:fs/promises");
const path = require("node:path");
const {chromium} = require(process.env.FRET_PLAYWRIGHT || "playwright-core");

async function main() {
  const [address, destination] = process.argv.slice(2);
  if (!address || !destination) throw Error("Pass a localhost preview URL and output directory.");
  const url = new URL(address);
  if (!["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)) {
    throw Error("The recorder expects the local production build.");
  }
  await mkdir(destination, {recursive: true});
  const browser = await chromium.launch({headless: true, args: ["--disable-background-networking"]});
  try {
    async function readyFrame(view) {
      await view.locator("#quiz-video").evaluate(async video => {
        const muted=video.muted;
        video.muted=true;
        await video.play();
        await new Promise((resolve,reject) => {
          const timer=setTimeout(() => reject(Error("The selected guitar clip did not play.")),5000);
          const next=(_,metadata) => {
            if (metadata.mediaTime >= .55) {clearTimeout(timer);resolve();}
            else video.requestVideoFrameCallback(next);
          };
          video.requestVideoFrameCallback(next);
        });
        video.pause();
        video.muted=muted;
      });
    }
    const page = await browser.newPage({viewport: {width: 1360, height: 820}, deviceScaleFactor: 1,
                                        reducedMotion: "no-preference"});
    await page.route(/^https?:/, route => new URL(route.request().url()).origin === url.origin
      ? route.continue() : route.abort());
    const snap = (name, locator) => locator.screenshot({path: path.join(destination,name+".png"),
                                                          animations: "disabled"});
    await page.goto(url.href, {waitUntil: "networkidle"});
    await page.locator("#guesses button").first().waitFor();
    await page.evaluate(() => document.fonts.ready);
    const live=page.locator("#live-video");
    async function pausedReading(label,time) {
      await page.locator('#live-chords [data-chord="'+label+'"]').click();
      await page.waitForFunction(()=>document.querySelector('#live-video').readyState>=2);
      await live.evaluate((v,t)=>{v.pause();v.currentTime=t;},time);
      await page.waitForFunction(t=>Math.abs(parseFloat(document.querySelector('#live-time').textContent)-t)<.035,
                                 time,{timeout:90000});
    }
    await pausedReading("G",.7);
    await page.locator("#live-shape svg").waitFor();
    await page.locator(".studio").scrollIntoViewIfNeeded();
    await snap("studio",page.locator(".studio"));
    await snap("live-screen",page.locator(".studio-screen"));
    await snap("live-fingering",page.locator(".studio-shape"));
    await page.locator(".studio-input summary").click();
    await snap("model-input",page.locator("#live-crop"));
    const model=await page.evaluate(async()=>{
      const area=document.querySelector('#live-studio');
      const manifestPath=area.dataset.modelManifest || '/model.json';
      const metadata=await (await fetch(manifestPath)).json();
      const crop=document.querySelector('#live-crop');
      const rgb=crop.getContext('2d').getImageData(0,0,224,224).data;
      if (new Set(rgb).size<40) throw Error('The screenshot needs a real decoded guitar frame.');
      return {name:metadata.name,sha256:metadata.onnx_sha256,modelFile:metadata.file,
              manifestPath,selected:'G',predicted:document.querySelector('#live-call').textContent,
              frameTime:document.querySelector('#live-time').textContent};
    });
    await writeFile(path.join(destination,"studio-reading.json"),JSON.stringify(model,null,2)+"\n");
    await page.locator(".studio-input summary").click();
    await pausedReading("E",.7);
    if (!(await page.locator("#live-credit").textContent()).includes("Andy Guitar")) {
      throw Error("The E-major lesson must include its source credit.");
    }
    await snap("studio-e",page.locator(".studio"));
    console.log("E teaching frame:",await page.locator("#live-call").textContent());

    // Record the application's real frame output and chord transitions at their observed times.
    const motion=path.join(destination,"live-motion");
    await mkdir(motion,{recursive:true});
    await live.evaluate(v=>{v.muted=true;});
    const frames=[];
    const choices=["E","G","D"];
    let choice=-1;
    const begin=performance.now();
    do {
      const t=(performance.now()-begin)/1000;
      const next=t<2.4?0:t<4.8?1:2;
      if(next!==choice){
        await page.locator('#live-chords [data-chord="'+choices[next]+'"]').click();
        choice=next;
      }
      const file="frame-"+String(frames.length).padStart(3,"0")+".jpg";
      await page.locator(".studio").screenshot({path:path.join(motion,file),type:"jpeg",quality:83});
      frames.push({file,at:(performance.now()-begin)/1000});
      await page.waitForTimeout(65);
    } while(performance.now()-begin<7400);
    await writeFile(path.join(motion,"frames.json"),JSON.stringify(frames)+"\n");
    await live.evaluate(v=>v.pause());
    await page.locator('#challenge').scrollIntoViewIfNeeded();
    await readyFrame(page);
    await snap("challenge", page.locator(".challenge-grid"));
    const challengeBox=await page.locator(".challenge-grid").boundingBox();
    const clipBox=await page.locator("#quiz-video").boundingBox();
    await writeFile(path.join(destination,"game-region.json"),JSON.stringify({
      left:(clipBox.x-challengeBox.x)/challengeBox.width,top:(clipBox.y-challengeBox.y)/challengeBox.height,
      right:(clipBox.x+clipBox.width-challengeBox.x)/challengeBox.width,
      bottom:(clipBox.y+clipBox.height-challengeBox.y)/challengeBox.height
    },null,2)+"\n");

    const guess = page.locator("#guesses button").filter({hasText: /^Am$|A minor/i}).first();
    await guess.click();
    await page.locator("#reveal").click();
    await page.locator("#quiz-result").waitFor();
    await snap("reveal", page.locator("#quiz-result"));
    await page.locator(".frame-details summary").click();
    await snap("reveal-frames",page.locator("#quiz-result"));

    const input = path.resolve(__dirname, "../web/demo-media/take-05.mp4");
    await page.locator("#file").setInputFiles(input);
    await page.waitForFunction(() => document.getElementById("video").readyState >= 2);
    await page.locator("#select-hand").click();
    await page.locator("#crop").evaluate(el => el.scrollIntoView({block:"center",behavior:"instant"}));
    const crop = await page.locator("#crop").boundingBox();
    if (!crop) throw Error("The visible hand-crop control was unavailable.");
    await page.mouse.move(crop.x + crop.width * .45, crop.y + crop.height * .20);
    await page.mouse.down();
    await page.mouse.move(crop.x + crop.width * .92, crop.y + crop.height * .85, {steps:8});
    await page.mouse.up();
    if (await page.locator("#analyze").isDisabled()) {
      const info = await page.locator("#crop").evaluate(el => {
        const r=el.getBoundingClientRect();
        return {x:r.x,y:r.y,width:r.width,height:r.height,topControl:
          document.elementFromPoint(r.x+r.width*.45,r.y+r.height*.2)?.tagName,
          note:document.getElementById("crop-note").textContent};
      });
      throw Error("A drawn hand region did not enable inference. "+JSON.stringify(info));
    }
    await page.locator("#analyze").click();
    await page.locator("#results").waitFor({state: "visible", timeout: 120000});
    const segments = page.locator("#segments .segment");
    const results = await segments.evaluateAll(nodes => nodes.map(n => n.dataset.chord));
    const firstKnown = results.findIndex(chord => chord !== "unknown");
    if (firstKnown >= 0) await segments.nth(firstKnown).locator("button").click();
    await snap("transcribe", page.locator("#transcribe .workspace"));
    await snap("upload-results",page.locator("#results"));
    console.log("Upload workbench segments:", results.join(", "));

    const mobile = await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:1,
                                          isMobile:true,hasTouch:true,reducedMotion:"reduce"});
    await mobile.route(/^https?:/, route => new URL(route.request().url()).origin === url.origin
      ? route.continue() : route.abort());
    await mobile.goto(url.href,{waitUntil:"networkidle"});
    await mobile.locator("#guesses button").first().waitFor();
    await mobile.evaluate(() => document.fonts.ready);
    if (await mobile.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) {
      throw Error("Mobile layout overflows horizontally.");
    }
    await mobile.waitForFunction(()=>/\d+\.\d+ s/.test(document.querySelector('#live-time').textContent),
                                 {},{timeout:90000});
    await snap("studio-mobile", mobile);
    await readyFrame(mobile);
    await snap("challenge-mobile", mobile.locator(".challenge-grid"));
    await mobile.getByRole("button",{name:"Play Take 01"}).click();
    await mobile.getByRole("button",{name:"G major",exact:true}).click();
    await mobile.locator("#reveal").click();
    const answers = await mobile.locator("#quiz-cards .answer-value").allTextContents();
    if (answers.join("|") !== "G major|G major|E minor") throw Error("Mobile reveal did not match saved calls.");
    await mobile.locator(".frame-details summary").click();
    const mobileFrames = mobile.locator("#frame-calls button");
    if (await mobileFrames.count() !== 10) throw Error("Missing sampled frames on mobile.");
    await mobileFrames.nth(3).click();
    await mobile.waitForFunction(() => Math.abs(document.querySelector("#quiz-video").currentTime - .8) < .06);
    await snap("reveal-mobile", mobile.locator("#quiz-result"));
    console.log("Captured desktop and mobile. Mobile chord reveal and frame seek passed.");
  } finally {
    await browser.close();
  }
}

main().catch(error => {console.error(error.message); process.exitCode=1;});
