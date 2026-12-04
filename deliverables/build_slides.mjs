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
  const s=body("Can the camera read Will’s G chord?","The diagram shows the chord we chose. The label over the video comes from the model");
  await fs.copyFile(path.join(here,"assets","live-studio.png"),path.join(work,"latest-studio.png"));
  await photo(s,"latest-studio.png","Live browser inference at 0.70 seconds. Will is playing G. The nine-chord model reports Em inside the video, and the reference diagram on the right shows G major.",155,192,964,458);
  const action=text(s,"Live studio link","Open the live studio",73,665,420,42,17,colors.green,true);
  action.text.get("Open the live studio").link={uri:web+"/#live-studio",isExternal:true};
  description(s,1,[web+"/#live-studio","Will’s G recording, shown with our nine-chord website baseline at 0.70 seconds."]);
}
{
  const s=body("Turn a clip into an editable chord sheet","Mark the hand, inspect a prediction, then correct the timeline before exporting");
  await photo(s,"region-D.jpg","A box around the fretting hand and nearby neck in Will’s D major recording.",76,238,548,308.25);
  await photo(s,"input-D.png","A padded square crop preserving the finger positions and neck.",672,255,262,262);
  text(s,"First step","Select the hand and neck",76,566,548,58,20,colors.green,true);
  text(s,"Second step","Pad to 224 × 224",669,566,282,52,20,colors.green,true);
  text(s,"Third step","Dm",957,286,254,110,66,colors.ink,true);
  text(s,"Output explanation","Nine-chord baseline\nGuitarist played D",961,423,237,106,17,colors.muted);
  const go=text(s,"Transcribe link","Open Transcribe",76,632,480,44,18,colors.green,true);
  go.text.get("Open Transcribe").link={uri:web+"/#transcribe",isExternal:true};
  description(s,2,["Group 26 midterm and browser preprocessing implementation. Will’s D_strum1.mp4.",
    "The D recording has 11 Dm baseline predictions in the saved five-Hz samples.",replayUrl]);
}
{
  const expanded=Boolean(final.expanded_fits);
  const paired=Boolean(final.view_fits);
  const diverse=Boolean(final.diversity_fits);
  const s=diverse
    ? body("Would six more guitarists help?","The two training runs shared their starting weights, chord mix and number of updates")
    : paired
    ? body("Does seeing both crops help?","We kept the images, random changes and training steps the same")
    : expanded
    ? body("Which training recipe held up?","Five MobileNetV2 fits, one development split and the same five target chords")
    : body("What changed during training?","Nine chords, two validation guitarists and one decision per sustained hold");
  const rows=study.validation_table;
  const score=(key,seed)=>rows.find(v=>v.Training===key && v.Seed===seed)?.Correct??"";
  const tableData=diverse ? [["Training performers","Correct holds","False accepts"],...final.diversity_fits]
    : paired ? [["Training view","Correct holds","False accepts"],...final.view_fits]
    : expanded ? [["Training recipe","Correct holds","False accepts"],...final.expanded_fits]
    : [["Training condition","Seed 581","Seed 582"],
    ["Reference",score("reference",581),score("reference",582)],
    ["Add 30 reviewed holds",score("10-data",581),"Single run"],
    ["Center crop brightness",score("11-lighting",581),"Single run"],
    ["Stage fine-tuning",score("12-schedule",581),score("12-schedule",582)]];
  const widths=expanded?[408,198,195]:[400,191,190];const y=paired?252:expanded?218:235,rowH=paired?77:expanded?54:63;
  const table=s.tables.add({rows:tableData.length,columns:3,left:75,top:y,width:widths.reduce((a,b)=>a+b,0),height:rowH*tableData.length,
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
  if(expanded){
    text(s,"Training image count",(diverse?final.diversity_rows:paired?final.view_rows:final.expanded_training_images).toLocaleString("en-US"),913,257,300,98,45,colors.green,true);
    text(s,"Training examples label","labeled training images",917,367,285,108,22,colors.ink);
    const explanation=diverse ? "Both fits recognized 16 target grips on development. The broader training set made one fewer false accept and won our selection rule."
      : paired ? ("Our validation winner was “"+final.view_selected+"”. Both models used only the wide crop for prediction.")
      : final.shape_training ?? ("Our validation winner was “"+final.selected_arm+"”");
    text(s,"Development results",explanation,76,582,1126,93,20,colors.muted);
  }else{
    text(s,"Baseline count","5 / 18",896,268,298,116,57,colors.green,true);
    text(s,"Baseline explanation","The deployed baseline on the same two players",900,394,294,146,23,colors.ink);
    text(s,"Development comparison",final.development,76,591,1133,69,18,colors.muted);
  }
  description(s,3,["Source: results/final_colab_2026_12_03/comparison.json, validation_table. These holds influenced checkpoint selection.",runUrl,
    "Ten-chord development  https://colab.research.google.com/drive/1essIDBlS23Lwjd4UjdnH9IO8opiKE1aB",
    ...final.sources.filter(source => source.startsWith("https://colab.research.google.com/"))]);
}
{
  const s=body(final.title,final.subtitle);
  const rows=final.joint_rows?[["Classifier","Correct targets","False accepts"],...final.joint_rows]:[["Held-out study","Candidate","Website"]];
  if(!final.joint_rows){
  if(!final.view_test) rows.push(["First ten-chord model",final.first_candidate,final.first_website],
                                ["Refitted ten-chord model",final.second_candidate,final.second_website]);
  if (final.five_test) rows.push(["Focused five-chord model",final.five_test.candidate,final.five_test.website]);
  if (final.expanded_test) rows.push(["Expanded five-chord model",final.expanded_test.candidate,final.expanded_test.website]);
  if (final.shape_test) rows.push(["Same-camera study winner",final.shape_test.candidate,final.shape_test.website]);
  if (final.view_test) rows.push(["Paired-view study winner",final.view_test.candidate,final.view_test.website]);
  }
  const rowHeight=rows.length>=6?47:rows.length===5?54:rows.length===4?66:84;
  const top=rows.length>=6?202:217;
  const table=s.tables.add({rows:rows.length,columns:3,left:76,top,width:1130,height:rowHeight*rows.length,
    columnWidths:[550,270,310],values:rows});
  table.styleOptions={headerRow:false,bandedRows:false,bandedColumns:false};
  table.borders.assign({style:"solid",fill:colors.paper,width:2});
  for(let row=0;row<rows.length;row++){
    table.rows[row].height=rowHeight;
    for(let col=0;col<3;col++){
      const cell=table.getCell(row,col);
      cell.fill=row===0?colors.ink:row%2?colors.pale:colors.paper;
      const pointSize=row===0?21:col===0?24:rows.length>=6?27:34;
      cell.text.style={...style(pointSize,row===0?colors.white:col===1?colors.green:colors.ink,true),
        alignment:col===0?"left":"center",verticalAlignment:"middle"};
      table.cells.block({row,column:col,rowCount:1,columnCount:1}).assign({margins:{left:15,right:15,top:5,bottom:5},anchor:"center"});
    }
  }
  text(s,"Five chord study",final.five_status,76,rows.length>=6?542:rows.length===5?527:510,1134,75,23,colors.ink);
  const go=text(s,"Study link","Open the results",76,628,456,42,18,colors.green,true);
  go.text.get("Open the results").link={uri:web+"/#project",isExternal:true};
  description(s,4,final.sources);
}
{
  const s=body(final.title_game,"Watch the recording or use the fingering clue, then choose before the reveal");
  await photo(s,"challenge.jpg","Will forms A minor on the guitar. His index finger presses the B string at the first fret.",76,213,628,387);
  text(s,"Audience options","A major\nA minor\nE minor",739,222,270,230,33,colors.ink,true);
  await photo(s,"challenge-qr.png","QR code opening the A minor round in the audience game.",1035,221,160,160);
  const go=text(s,"Game link","Play this take",1007,394,214,51,17,colors.green,true,{alignment:"center"});
  go.text.get("Play this take").link={uri:web+"/?take=take-05#challenge",isExternal:true};
  text(s,"Clue title","Fingering clue",741,494,413,47,20,colors.green,true);
  text(s,"Clue","Low to high strings\nMuted, open, 2, 2, 1, open",741,550,464,90,20,colors.muted);
  description(s,5,["Will’s original Am_strum1.mp4 and recorded game decisions.",replayUrl,web+"/?take=take-05#challenge"]);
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
  layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-bullet-geometry","--require-native-table-slide","4","--require-native-table-slide","5"],
  requiredNativeTableOwnerSlides:[4,5],fontPolicy:{basis:"design",families:[font]},
  verifyArtifactToolImport:true,receiptPath:path.join(stage,"check.json")
});
const target=path.join(work,"Fret_Group26_Demo_Day.pptx");
await fs.copyFile(checked,target);
await fs.copyFile(checked,path.join(here,"Group26_Demo_Slides.pptx"));
const pdfFilter='pdf:impress_pdf_Export:{"UseTaggedPDF":{"type":"boolean","value":"true"},"PDFUACompliance":{"type":"boolean","value":"true"}}';
execFileSync(path.join(runtime,"bin/override/soffice"),["--headless","--convert-to",pdfFilter,"--outdir",work,target]);
await fs.copyFile(path.join(work,"Fret_Group26_Demo_Day.pdf"),path.join(here,"Group26_Demo_Slides.pdf"));
await fs.writeFile(path.join(work,"current-render.txt"),renderDir);
console.log(target,renderDir);
