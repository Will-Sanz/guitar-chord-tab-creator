"""Generate the submission proposal from saved, reproducible experiment results."""
import json
import re
from pathlib import Path
import cv2
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.lib.pagesizes import letter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import appearance_features
from predict import crop_roi
from recorded_experiment import ROI

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report';OUT.mkdir(exist_ok=True)
def read(path):return json.loads((ROOT/path).read_text())
base=read('results/metrics.json');app=read('results/appearance_metrics.json')
recorded=read('results/recorded/metrics.json');demo=read('results/recorded_demo/evaluation.json')
tests=(ROOT/'results/test_run.txt').read_text();n_tests=int(re.search(r'Ran (\d+) tests',tests).group(1))
assert '\nOK\n' in tests
cap=cv2.VideoCapture(str(ROOT/'data/recorded_strums/clips/G_strum3.mp4'));cap.set(cv2.CAP_PROP_POS_MSEC,1000);ok,frame=cap.read();cap.release()
assert ok
crop=crop_roi(frame,ROI)[0];edge=appearance_features(crop)[2]
cv2.imwrite(str(OUT/'recorded_hand.jpg'),crop);cv2.imwrite(str(OUT/'recorded_edges.png'),edge)
styles=getSampleStyleSheet()
for name,size,leading,font in [('TitleCustom',22,25,'Helvetica-Bold'),('Deck',10,13,'Helvetica'),('BodyCustom',9.5,12.2,'Helvetica'),('SectionCustom',12,15,'Helvetica-Bold'),('SmallCustom',8,10.3,'Helvetica'),('CellCustom',8.5,10.8,'Helvetica')]:
 styles.add(ParagraphStyle(name=name,fontName=font,fontSize=size,leading=leading,spaceAfter=6,textColor=colors.HexColor('#173f43') if name in ('TitleCustom','SectionCustom') else colors.HexColor('#20292c')))
story=[]
def p(text,style='BodyCustom'):return Paragraph(str(text),styles[style])
def add(text,style='BodyCustom'):story.append(p(text,style))
def heading(text):story.append(Spacer(1,4));add(text,'SectionCustom')
def table(rows,widths):
 t=Table([[p(c,'CellCustom') for c in row] for row in rows],colWidths=widths,hAlign='LEFT')
 t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#d9eae7')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f0f5f5'),colors.white])]))
 story.append(t);story.append(Spacer(1,7))

def result_row(name,m):return [name,f"{round(m['accuracy']*m['n'])}/{m['n']}",f"{m['accuracy']:.1%}",f"{m['macro_f1']:.3f}"]

add('Guitar Chord Tab Creator','TitleCustom')
add('CIS 5810 | Final Project Proposal | Group 26 | Option 1<br/>October 11, 2026','Deck')
table([['Member','Email'],['Amiel Shah','amiels@wharton.upenn.edu'],['Sachith Mankala','sachithm@engineering.upenn.edu'],['Will Sanz','willsanz@engineering.upenn.edu']],[155,361])
heading('1. Goal, audience, and pipeline')
add('Our goal is to help beginner guitarists obtain a readable chord sequence from a performance video. The initial vocabulary is G, C, D, Em, and Am in standard tuning without a capo. The prototype outputs timestamped chord estimates and stored reference fingerings; it does not recover exact played voicings or note-level tablature. Robust recognition under finger occlusion remains the research goal, not an established capability.')
table([['Input / crop','Visual features','Classifier / time','Outputs'],['Video; one manually supplied fixed fretting-hand region','Grayscale, Gaussian smoothing, Canny edges, spatial descriptors','3-nearest neighbors; weak-vote rejection; causal five-frame vote','Annotated video with reference tabs, timeline JSON, CSV, text tabs']],[118,141,133,124])
add('The current descriptor concatenates 16 x 16 normalized grayscale intensities with a 16 x 16 edge-density grid from a 128 x 128 crop. Canny uses a 5 x 5 Gaussian blur (sigma 1) and thresholds 50/100. Edge weight is chosen on validation data; k=3 is fixed. Features, classification, video output, and independent audio diagnostics are separate modules. Audio and chord labels are never inputs to visual inference.')
heading('2. Baseline and image-based iterations')
add('The initial MediaPipe [1] branch wrist-centers and scale-normalizes 21 hand landmarks, then uses 3-NN. On a pinned five-class image subset [2] (300 train / 100 validation / 63 test), the detector finds hands in only 50/300, 16/100, and 12/63 images. Missing detections count as errors. Adding local Canny features leaves 5/63 correct, motivating a direct appearance descriptor that bypasses detection.')
table([['Image experiment','Correct','Accuracy','Macro F1'],result_row('Landmark baseline',base['test_baseline']),result_row('Direct grayscale, no detector',app['test_intensity_only']),result_row('Grayscale + Canny edges',app['test_appearance'])],[261,82,88,85])
add('Adding edges improves 46/63 to 48/63 (+3.2 points), with weight 1 selected from {0.25, 0.5, 1, 2}. This is a small exploratory gain. Exact decoded-image and named-source overlaps were checked; none were found in the subset. Player/take identities and near-duplicate status are unknown, and the test split was inspected during development. These scores are not evidence of new-player generalization.','SmallCustom')
add('<b>Course connection:</b> Homework 2 covers image gradients, non-maximum suppression, and hysteresis, used here through OpenCV Canny. MediaPipe and librosa are external packages; course coverage of 3-NN and temporal voting was not verified.','SmallCustom')

story.append(PageBreak())
heading('3. Real-footage adaptation and evaluation')
add('Will supplied five phone recordings, one per chord, totaling about 50 seconds at 1080p/30 fps. We extracted three non-overlapping strum segments from each, preserving video/audio and recording exact boundaries and source hashes. These are <b>15 segments from five recordings, not 15 independent takes</b>. Chord labels come from the supplied filenames.')
add('For a within-recording development test, first strums train, second strums select edge weight, and third strums are held out. Sampling at 5 fps, with edge buffers, gives 51 training, 54 validation, and 48 test frames. One fixed normalized crop (0.45, 0.20, 0.92, 0.85) is used for every chord. Weight 1 is selected by validation macro F1; the saved model contains only first-strum examples. No held-out frames are added to training.')
table([['Same-recording test (48 frames)','Correct','Accuracy','Macro F1'],result_row('Existing public-image model',recorded['original_image_model']),result_row('Retrained grayscale',recorded['adapted_intensity']),result_row('Retrained grayscale + Canny',recorded['adapted_edges']),result_row('Control: region outside fretting hand',recorded['background_control'])],[261,82,88,85])
add('<b>Iteration finding:</b> The public-image model transfers poorly (6/48). Retraining with matching footage yields 48/48 for both intensity-only and edge-enhanced descriptors, so edges show no incremental gain here. Crucially, a control crop excluding the fretting hand also achieves 48/48. Recording-specific appearance can therefore explain the score; the experiment does not establish that the classifier learned chord hand shapes.')
figure=Table([[Image(str(OUT/'recorded_hand.jpg'),width=154,height=154*crop.shape[0]/crop.shape[1]),Image(str(OUT/'recorded_edges.png'),width=112,height=112),p('G example from a third-strum clip.<br/><br/>Left: shared fixed crop.<br/>Middle: Canny map.<br/><br/>Crop includes context; neither segmentation nor automatic fretboard localization is implemented.','SmallCustom')]],colWidths=[171,130,215])
figure.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE')]));story.append(figure);story.append(Spacer(1,7))
add(f'<b>End-to-end video result:</b> Applying the trained model and five-frame vote to all five third-strum clips gives {round(demo["frames"]["accuracy"]*demo["frames"]["n"])}/{demo["frames"]["n"]} correct frames ({demo["frames"]["accuracy"]:.1%}; macro F1 {demo["frames"]["macro_f1"]:.3f}) and 5/5 correct clip-majority labels. One C frame is labeled D. The audio-preserving demo joins these clips with cuts; it does not test live chord transitions or switch latency.')
add('<b>Validity limits:</b> There are zero independent held-out source recordings; nearby frames are strongly correlated and hand pose, scene, and player are shared. The holdout has now been inspected. A separate licensed unfamiliar blues clip [3] runs through the pipeline but mostly produces G/unknown. We claim a working matched-recording prototype, not general guitar transcription or occlusion robustness.','SmallCustom')

story.append(PageBreak())
heading('4. Audio diagnostics and software verification')
add('A separate 36-template STFT chroma checker provides approximate audio corroboration. On the five held-out strums, 7 of 10 one-second windows are non-ambiguous and agree with the supplied chord labels; 3 are ambiguous. These are heuristic estimates, not independently verified ground truth. They are never used to train or score the visual classifier.')
add('The tuning utility uses librosa pYIN [4] to measure one selected open string relative to A4=440 Hz and report cents sharp/flat, rejecting weak or unstable evidence. Tests cover all six strings, synthetic +/-25-cent shifts, silence, and six isolated notes in a published tuning reference [5]. It does not infer tuning from strummed chords; the supplied chord recordings do not validate string-by-string tuning.')
add(f'<b>Verification:</b> {n_tests} local unit/integration tests pass, covering feature normalization, classification, unknown handling, split leakage checks, recording-to-model-to-video execution, pitch estimation, and audio-preserving cuts. All 15 exported clips and the final demo were decoded, and durations, audio streams, and frame counts were checked. Software tests establish implementation behavior, not recognition generalization.')
heading('5. Improvement plan, milestones, and member duties')
table([['When','Planned work and evidence','Lead'],['Oct 12-25: first TA meeting','Review baseline and background control. Design source-disjoint recordings across players/views; keep source groups intact.','Amiel: data/labels'],['By Nov 20: midterm','At least 3 further iterations: hand/fretboard localization; geometry or feature/classifier comparison; temporal filtering with switch latency.','Sachith: features/models; Will: evaluation'],['Nov 21-Dec 6: demo','At least 3 further iterations beyond midterm: controlled occlusion tests, unknown-chord rejection, and interaction/runtime improvements. Prepare 5-minute demo.','All; Will integrates'],['Dec 7-10: final report','Package experiments, code, demo, lessons learned, and failure cases. Report source-disjoint accuracy/F1, coverage, sequence errors, and latency.','All']],[105,303,108])
add('The next scientific priority is separating hand-shape evidence from scene cues. Compare hand-only or geometrically normalized regions against intensity and edge baselines on unseen recordings; retain a background control and visible/occluded subsets. <b>TA request:</b> feedback on the appearance fallback and the evaluation needed to substantiate an occlusion claim.','SmallCustom')
add('<b>Code and demo:</b> <link href="https://github.com/Will-Sanz/guitar-chord-tab-creator" color="#17626a">github.com/Will-Sanz/guitar-chord-tab-creator</link> (private team repository). Reproduction commands, source manifests, all predictions, models, and an audio-preserving demo are included. The PDF contains the proposal evidence without requiring repository access.','SmallCustom')
add('<b>References.</b> [1] Zhang et al., <i>MediaPipe Hands</i> (2020), arxiv.org/abs/2006.10214. [2] huggingface.co/datasets/dduka/guitar-chords, revision 4781653; upstream school/guztiart datasets credited in data/SOURCES.md. [3] Bernd Voss, <i>Copito Blues guitar</i>, Wikimedia Commons, CC BY 2.0; excerpted and annotated. [4] librosa.org/doc/main: pYIN and chroma_stft documentation. [5] Evil berry, <i>Standard-Stimmung.ogg</i>, Wikimedia Commons, public domain. Course reference: CIS 5810 Homework 2, Canny Edge Detection.','SmallCustom')
add('<b>AI-use disclosure.</b> OpenAI Codex generated the implementation, tests, experiment scripts, and report prose; assisted with source discovery, clip preparation, and result analysis; and executed the recorded checks. Generated code and prose were used directly. Will supplied the five labeled guitar recordings. Member duties above describe planned work, not completed contributions.','SmallCustom')

def footer(canvas,doc):
 canvas.setStrokeColor(colors.HexColor('#bfd2d0'));canvas.line(48,40,564,40)
 canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#46606a'))
 canvas.drawString(48,28,'Group 26 | CIS 5810 | Final Project Proposal');canvas.drawRightString(564,28,str(doc.page))
path=OUT/'group26_project_proposal.pdf'
doc=SimpleDocTemplate(str(path),pagesize=letter,rightMargin=48,leftMargin=48,topMargin=42,bottomMargin=50,title='Guitar Chord Tab Creator - Final Project Proposal',author='Group 26: Amiel Shah, Sachith Mankala, Will Sanz')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
from pypdf import PdfReader
assert len(PdfReader(path).pages)==3,'Proposal must fit three pages'
print(path)
