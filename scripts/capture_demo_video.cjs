/* Capture the real local website for the offline movie without a visible browser. */
const {mkdir} = require("node:fs/promises");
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
                                        reducedMotion: "reduce"});
    await page.route(/^https?:/, route => new URL(route.request().url()).origin === url.origin
      ? route.continue() : route.abort());
    const snap = (name, locator) => locator.screenshot({path: path.join(destination,name+".png"),
                                                          animations: "disabled"});
    await page.goto(url.href, {waitUntil: "networkidle"});
    await page.locator("#guesses button").first().waitFor();
    await page.evaluate(() => document.fonts.ready);
    await snap("studio", page);
    await readyFrame(page);
    await snap("challenge", page.locator(".challenge-grid"));

    const guess = page.locator("#guesses button").filter({hasText: /^Am$|A minor/i}).first();
    await guess.click();
    await page.locator("#reveal").click();
    await page.locator("#quiz-result").waitFor();
    await snap("reveal", page.locator("#quiz-result"));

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
    await snap("studio-mobile", mobile);
    await readyFrame(mobile);
    await snap("challenge-mobile", mobile.locator(".challenge-grid"));
    await mobile.getByRole("button",{name:"Play Take 01"}).click();
    await mobile.getByRole("button",{name:"G major",exact:true}).click();
    await mobile.locator("#reveal").click();
    const answers = await mobile.locator("#quiz-cards .answer-value").allTextContents();
    if (answers.join("|") !== "G major|G major|E minor") throw Error("Mobile reveal did not match saved calls.");
    await mobile.locator(".frame-details summary").click();
    const frames = mobile.locator("#frame-calls button");
    if (await frames.count() !== 10) throw Error("Missing sampled frames on mobile.");
    await frames.nth(3).click();
    await mobile.waitForFunction(() => Math.abs(document.querySelector("#quiz-video").currentTime - .8) < .06);
    await snap("reveal-mobile", mobile.locator("#quiz-result"));
    console.log("Captured desktop and mobile. Mobile chord reveal and frame seek passed.");
  } finally {
    await browser.close();
  }
}

main().catch(error => {console.error(error.message); process.exitCode=1;});
