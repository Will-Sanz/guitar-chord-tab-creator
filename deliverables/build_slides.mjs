// Run build_report.py first. The team can edit the exported native presentation directly.
import fs from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import { fileURLToPath, pathToFileURL } from "node:url";
import { execFileSync } from "node:child_process";

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.dirname(here);
const work = path.join(repo, "scratch/submission-kit");
const runtime = process.env.FRET_DOCUMENT_RUNTIME ??
  path.join(os.homedir(), ".cache/codex-runtimes/codex-primary-runtime/dependencies");
process.env.RUNTIME_NODE_MODULES ??= path.join(runtime, "node/node_modules");
const skill = process.env.FRET_PRESENTATION_SKILL ??
  path.join(os.homedir(), ".codex/plugins/cache/openai-primary-runtime/presentations/26.1203.11240/skills/presentations");
const importPath = name => import(pathToFileURL(name).href);
const { Presentation, PresentationFile } = await importPath(
  path.join(runtime, "node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs")
);
const { defineLayoutSlot, fillLayoutSlot } = await importPath(path.join(skill, "container_tools/native_layout_slots.mjs"));
const { finalizePresentation } = await importPath(path.join(skill, "container_tools/artifact_tool_utils.mjs"));
const python = path.join(runtime, "python/bin/python3");
const parse = async file => JSON.parse(await fs.readFile(file, "utf8"));
const notes = await parse(path.join(work, "speaking.json"));
const final = await parse(path.join(work, "release-for-slides.json"));
const study = await parse(path.join(repo, "results/final_colab_2026_12_03/comparison.json"));
const colors = { paper:"#FBFAF5", ink:"#202623", green:"#195A46", pale:"#E8EEE9",
  muted:"#47554D", amber:"#F4BB71", white:"#FFFFFF", light:"#C2CFC5" };
const clear = {style:"solid", fill:"none", width:0};
const font = "Arial";
const web = "https://guitar-chord-tab-creator.vercel.app";
const runUrl = "https://colab.research.google.com/drive/17OUYlINu-ipzFdKPW9vPh4FjIqCKGA5z";
const replayUrl = "https://colab.research.google.com/drive/1JYsV2WlCwC1_mbaeGSAVNpDY5ZiugMau";
const deck = Presentation.create({slideSize:{width:1280,height:720}});
const master = deck.masters.add("Fret presentation");
const bodyLayout = deck.layouts.add("Research talk");
bodyLayout.setParentLayoutId(master.id);
const style = (pt, color, bold=false) => ({fontSize:`${pt}pt`,typeface:font,color,bold,insets:0,
  verticalAlignment:"top",wrap:"square",autoFit:"none"});
const slot = (layout, name, type, index, left, top, width, height, pt, color, bold=false) =>
  defineLayoutSlot(layout,{name,type,index,position:{left,top,width,height},style:style(pt,color,bold)});
const bodyTitle = slot(bodyLayout,"Title","title",0,74,53,1128,76,39,colors.ink,true);
const bodySub = slot(bodyLayout,"Subtitle","subtitle",1,76,135,1119,62,19,colors.muted);
const coverLayout=deck.layouts.add("Title");
coverLayout.setParentLayoutId(master.id);
const coverTitle=slot(coverLayout,"Title","title",0,66,176,475,130,82,colors.white,true);
const pictureInfo=[];

function text(slide,name,value,left,top,width,height,pt,color=colors.ink,bold=false,options={}) {
  const shape=slide.shapes.add({name,geometry:"textbox",position:{left,top,width,height},fill:"none",line:clear});
  shape.text=value;
  shape.text.style={...style(pt,color,bold),...options};
  return shape;
}
async function photo(slide,file,alt,left,top,width,height){
  const raw=await fs.readFile(path.join(work,file));
  const blob=raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength);
  slide.images.add({blob,contentType:file.endsWith(".png")?"image/png":"image/jpeg",alt,fit:"contain",
    position:{left,top,width,height}});
  const ix=deck.slides.items.indexOf(slide);
  (pictureInfo[ix]??=[]).push(alt);
}
function description(slide,index,sources){
  const n=notes[index];
  slide.speakerNotes.text=`${n[0]}   ${n[1]}\n\n${n[3]}\n\n${n[4]}\n\nEvidence\n${sources.join("\n")}`;
}
function body(title,subtitle){
  if(title.endsWith(".")||subtitle.endsWith(".")) throw Error("A slide heading has a final period");
  const s=deck.slides.add({layoutId:bodyLayout.id});
  s.background.fill=colors.paper;
  fillLayoutSlot(s,bodyTitle,title);
  fillLayoutSlot(s,bodySub,subtitle);
  return s;
}
{
  const s=deck.slides.add({layoutId:coverLayout.id});s.background.fill=colors.ink;
  await photo(s,"cover.jpg","Will’s fretting hand holds a guitar chord on an acoustic guitar.",572,0,708,720);
  text(s,"Course","CIS 5810    GROUP 26",74,64,467,44,17,colors.amber,true);
  fillLayoutSlot(s,coverTitle,"Fret");
  text(s,"Project description","Read guitar chords\nfrom a video",76,307,466,122,31,colors.white);
  text(s,"Presenters","Amiel Shah\nSachith Mankala\nWill Sanz",76,549,427,135,18,colors.light);
  description(s,0,["Group 26 submitted midterm, November 20, 2026. Cover still from Will’s recording, G_strum1.mp4."]);
}
{
  const s=body("Which chord is Will playing?","Pick a chord, then compare your guess with the model");
  await photo(s,"challenge.jpg","Will plays a chord with his index finger on the first fret of the B string.",76,215,665,410);
  const x=794;
  text(s,"Response choices","A major\nA minor\nE minor",x,226,236,224,34,colors.ink,true);
  await photo(s,"challenge-qr.png","QR code to open this recording directly in the audience challenge.",1048,222,156,156);
  const play=text(s,"Open challenge","Play this take",1026,396,200,39,16,colors.green,true,{alignment:"center"});
  play.text.get("Play this take").link={uri:web+"/?take=take-05#challenge",isExternal:true};
  text(s,"Clue heading","Fingering clue",x,480,378,38,19,colors.green,true);
  text(s,"Clue description","Low to high strings\nMuted, open, 2, 2, 1, open",x,526,401,116,19,colors.muted);
  description(s,1,["Source: Will’s Am_strum1.mp4, recorded October 11, 2026.",replayUrl]);
}
{
  const s=body("How Fret reads the fretting hand","The browser samples five frames each second and uses the guitar image for recognition");
  await photo(s,"region-D.jpg","A box around the fretting hand and nearby neck in Will’s D major recording.",76,238,548,308.25);
  await photo(s,"input-D.png","A padded square crop preserving the finger positions and neck.",672,255,262,262);
  text(s,"First step","Select the hand and neck",76,566,548,58,20,colors.green,true);
  text(s,"Second step","Pad to 224 × 224",669,566,282,52,20,colors.green,true);
  text(s,"Third step","Dm",957,286,254,110,66,colors.ink,true);
  text(s,"Output explanation","Baseline prediction\nGuitarist played D",961,423,237,106,17,colors.muted);
  description(s,2,["Group 26 midterm and browser preprocessing implementation. Will’s D_strum1.mp4.",
    "The D recording has 11 Dm baseline predictions in the saved five-Hz samples.",replayUrl]);
}
{
  const s=body("What changed during training?","Nine chords, two validation guitarists and one decision per sustained hold");
  const rows=study.validation_table;
  const score=(key,seed)=>rows.find(v=>v.Training===key && v.Seed===seed)?.Correct??"";
  const tableData=[["Training condition","Seed 581","Seed 582"],
    ["Reference",score("reference",581),score("reference",582)],
    ["Add 30 reviewed holds",score("10-data",581),"Single run"],
    ["Center crop brightness",score("11-lighting",581),"Single run"],
    ["Stage fine-tuning",score("12-schedule",581),score("12-schedule",582)]];
  const widths=[400,191,190];const y=235,rowH=63;
  const table=s.tables.add({rows:tableData.length,columns:3,left:75,top:y,width:781,height:315,
    columnWidths:widths,values:tableData});
  table.styleOptions={headerRow:false,bandedRows:false,bandedColumns:false};
  table.borders.assign({style:"solid",fill:colors.paper,width:1});
  for(let r=0;r<tableData.length;r++){
    table.rows[r].height=rowH;
    for(let c=0;c<3;c++){
      const cell=table.getCell(r,c);
      cell.fill=r===0?colors.ink:r%2===1?colors.pale:colors.paper;
      cell.text.style={...style(18,r===0?colors.white:colors.ink,r===0||c===0),
        alignment:c===0?"left":"right",verticalAlignment:"middle"};
      table.cells.block({row:r,column:c,rowCount:1,columnCount:1}).assign({margins:{left:16,right:16,top:8,bottom:8},anchor:"center"});
    }
  }
  text(s,"Baseline count","5 / 18",896,268,298,116,57,colors.green,true);
  text(s,"Baseline explanation","The deployed baseline on the same two players",900,394,294,146,23,colors.ink);
  text(s,"Compute","All six fits ran on a Google Colab Tesla T4.",76,591,960,44,18,colors.muted);
  description(s,3,["Source: results/final_colab_2026_12_03/comparison.json, validation_table. These holds influenced checkpoint selection.",runUrl]);
}
{
  const s=body("Correct a chord before export","Will’s G major recording shows why the chord sheet stays editable");
  await photo(s,"frame-G.jpg","Original team recording showing the guitarist holding G major.",75,237,630,354.375);
  text(s,"Baseline label","Website baseline",763,239,414,40,21,colors.muted);
  text(s,"Baseline output","E minor",759,285,435,88,44,colors.ink,true);
  text(s,"Candidate label","Staged training",763,408,414,40,21,colors.muted);
  text(s,"Candidate output","G major",759,454,435,88,44,colors.green,true);
  text(s,"Correction workflow","Replay the segment, choose the played chord and export the sheet.",76,625,1111,48,19,colors.muted);
  description(s,4,["Saved replay for G_strum1.mp4, ten samples from 0.2 to 2.0 seconds. This team example is outside the evaluation counts.",replayUrl,web]);
}
{
  const title=final?"How did Fret score on new performers?":"Can Fret recognize a new guitarist?";
  const sub=final?`${final.player_count} performers across ${final.labels.length} chord labels`:
    "Three new instructors each played ten chords twice";
  const s=body(title,sub);
  const numerator=final?`${final.correct} / ${final.total}`:"60 holds";
  const context=final?`${final.model} on the independent hold set`:"54 original chord holds plus 6 B minor holds";
  text(s,"Measured result",numerator,75,251,641,132,78,colors.green,true);
  text(s,"Score interpretation",context,80,395,655,122,24,colors.ink);
  const explain=final?(final.slide_decision??final.decision):"75% requires 41/54 on nine chords and 45/60 on ten. Both scores are pending.";
  text(s,"Test decision",explain,80,552,675,99,17,colors.muted);
  await photo(s,"website-qr.png","QR code to the Fret demo website. The full URL is printed below.",864,218,284,284);
  text(s,"Try the demo","Try Fret",862,518,292,54,25,colors.ink,true,{alignment:"center"});
  const urlText=text(s,"Website address","guitar-chord-tab-creator.vercel.app",751,581,498,42,17,colors.green,false,{alignment:"center"});
  urlText.text.get("guitar-chord-tab-creator.vercel.app").link={uri:web,isExternal:true};
  description(s,5,[final?.source??"Frozen protocol, instructors and 60-hold manifest: https://github.com/Will-Sanz/guitar-chord-tab-creator/tree/main/results/award_test_2026_12_03",web]);
}

await fs.mkdir(work,{recursive:true});
const stage=await fs.mkdtemp(path.join(work,"deck-build-"));
const renderDir=path.join(stage,"renders");await fs.mkdir(renderDir);
for(let i=0;i<deck.slides.items.length;i++){
  const png=await deck.export({slide:deck.slides.items[i],format:"png",scale:1});
  await fs.writeFile(path.join(renderDir,`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
}
const candidate=path.join(stage,"source.pptx");
await (await PresentationFile.exportPptx(deck)).save(candidate);
await fs.writeFile(path.join(stage,"picture-descriptions.json"),JSON.stringify(pictureInfo));
// The current writer omits image descriptions in the exported XML. Include the
// same source descriptions we authored in the presentation model.
execFileSync(python,["-c",`
import sys,json,zipfile
from pathlib import Path
from lxml import etree as E
slidefile,desc=map(Path,sys.argv[1:3]); alts=json.loads(desc.read_text())
ps="http://schemas.openxmlformats.org/presentationml/2006/main"
with zipfile.ZipFile(slidefile) as original:
 with zipfile.ZipFile(slidefile.with_suffix(".annotated.pptx"),"w") as dest:
  for item in original.infolist():
   raw=original.read(item)
   if item.filename.startswith("ppt/slides/slide") and item.filename.endswith(".xml") and "/_rels/" not in item.filename:
    num=int(item.filename.split("slide")[-1].split(".")[0]); root=E.fromstring(raw)
    pics=root.findall(".//{%s}pic/{%s}nvPicPr/{%s}cNvPr"%(ps,ps,ps)); labels=alts[num-1] or [] if num<=len(alts) else []
    if len(pics)!=len(labels): raise ValueError((num,len(pics),len(labels)))
    for node,label in zip(pics,labels): node.set("descr",label)
    raw=E.tostring(root,encoding="UTF-8",xml_declaration=True,standalone=True)
   dest.writestr(item,raw)
slidefile.with_suffix(".annotated.pptx").replace(slidefile)
`,candidate,path.join(stage,"picture-descriptions.json")]);
const checked=path.join(stage,"output","checked.pptx");
await fs.mkdir(path.dirname(checked));
await finalizePresentation({
  workspaceDir:work,candidatePath:candidate,finalPath:checked,pythonExecutable:python,
  integrityValidatorPath:path.join(skill,"container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(skill,"container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-bullet-geometry","--require-native-table-slide","4"],
  requiredNativeTableOwnerSlides:[4],fontPolicy:{basis:"design",families:[font]},
  verifyArtifactToolImport:true,receiptPath:path.join(stage,"check.json")
});
const target=path.join(work,"Fret_Group26_Demo_Day.pptx");
await fs.copyFile(checked,target);
const pdfFilter='pdf:impress_pdf_Export:{"UseTaggedPDF":{"type":"boolean","value":"true"},"PDFUACompliance":{"type":"boolean","value":"true"}}';
execFileSync(path.join(runtime,"bin/override/soffice"),["--headless","--convert-to",pdfFilter,"--outdir",work,target]);
await fs.copyFile(path.join(work,"Fret_Group26_Demo_Day.pdf"),path.join(here,"Group26_Demo_Slides.pdf"));
await fs.writeFile(path.join(work,"current-render.txt"),renderDir);
console.log(target,renderDir);
