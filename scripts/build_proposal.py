"""Build the three-page proposal directly from recorded experiment outputs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib.pagesizes import letter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report';OUT.mkdir(exist_ok=True)
base=json.loads((ROOT/'results/metrics.json').read_text())
app=json.loads((ROOT/'results/appearance_metrics.json').read_text())
video=json.loads((ROOT/'results/real_video_demo/summary.json').read_text())
audio=json.loads((ROOT/'results/audio_crosscheck.json').read_text())

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(figsize=(6.8,2.6),layout='constrained')
cm=np.asarray(app['test_appearance']['confusion_matrix'])[:,:5]
im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(15,cm.max()))
ax.set_xticks(range(5),app['test_appearance']['labels']);ax.set_yticks(range(5),app['test_appearance']['labels'])
ax.set_xlabel('Predicted chord');ax.set_ylabel('Dataset label')
for i in range(5):
 for j in range(5):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>7 else '#162c3c')
fig.colorbar(im,ax=ax,label='Number of images',shrink=.85)
fig.savefig(OUT/'confusion.png',dpi=180);plt.close(fig)

styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleCustom',fontName='Helvetica-Bold',fontSize=23,leading=26,textColor=colors.HexColor('#123d43'),spaceAfter=6))
styles.add(ParagraphStyle(name='Deck',fontName='Helvetica',fontSize=10,leading=13,textColor=colors.HexColor('#46606a'),spaceAfter=10))
styles.add(ParagraphStyle(name='BodyCustom',fontName='Helvetica',fontSize=9.6,leading=12.4,spaceAfter=7))
styles.add(ParagraphStyle(name='SectionCustom',fontName='Helvetica-Bold',fontSize=12,leading=15,textColor=colors.HexColor('#123d43'),spaceBefore=7,spaceAfter=6))
styles.add(ParagraphStyle(name='SmallCustom',fontName='Helvetica',fontSize=8,leading=10.3,spaceAfter=5))
styles.add(ParagraphStyle(name='CellCustom',fontName='Helvetica',fontSize=8.6,leading=11))
story=[]
def p(text,style='BodyCustom'):return Paragraph(text,styles[style])
def add(text,style='BodyCustom'):story.append(p(text,style))
def heading(text):add(text,'SectionCustom')
def table(rows,widths,header=True):
 t=Table([[p(str(c),'CellCustom') for c in row] for row in rows],colWidths=widths,hAlign='LEFT')
 commands=[('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#8bb9b0')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f0f5f5'),colors.white])]
 if header:commands.append(('BACKGROUND',(0,0),(-1,0),colors.HexColor('#d9eae7')))
 t.setStyle(TableStyle(commands));story.append(t);story.append(Spacer(1,7))

add('Guitar Chord Tab Creator','TitleCustom')
add('CIS 5810 | Final Project Proposal | Option 1 | Group 26<br/>Draft for group review | October 11, 2026','Deck')
table([['Member','Email'],['Amiel Shah','amiels@wharton.upenn.edu'],['Sachith Mankala','sachithm@engineering.upenn.edu'],['Will Sanz','willsanz@engineering.upenn.edu']],[160,356])
heading('1. Goal, audience, and scope')
add('We aim to help beginner guitarists recover a readable chord sequence from video when a chord chart is unavailable. The initial vocabulary is G, C, D, Em, and Am, with standard tuning and no capo. Outputs are timestamped chord estimates and stored reference fingerings. Recovering exact string contacts, played voicings, melody notes, and rhythm is outside the current prototype.')
add('Our original hypothesis is that whole-hand shape can support recognition despite finger occlusion. We have not established that robustness. The first experiment instead exposed poor hand-detection coverage, motivating a simpler appearance-based fallback. The application executes on real video, but reliable transcription of unfamiliar performances remains unvalidated.')
heading('2. Pipeline and modular design')
table([['Input','Features','Decision','Output'],['Recorded video; manual fixed hand/fretboard crop','128 x 128 grayscale image; Gaussian blur; intensity and Canny edge descriptors','3-nearest neighbors; reject weak votes; trailing five-frame vote','Annotated video, chord timeline, reference tabs']],[118,153,124,121])
add('<b>Baseline branch:</b> MediaPipe supplies 21 hand landmarks. We subtract the wrist, normalize palm scale, flatten the coordinates, normalize the vector, and classify with 3-NN. A missing hand yields an unknown prediction and counts as an error. The pretrained tracker is external; no chord network is pretrained.')
add('<b>Appearance branch:</b> A 16 x 16 normalized grayscale descriptor is concatenated with a 16 x 16 Canny edge-density grid. Canny thresholds are 50/100 after 5 x 5 Gaussian smoothing. We compare intensity-only features against intensity plus weighted edges using the same classifier. The crop is supplied by the user, not automatically localized.')
add('<b>Course connection:</b> The available Homework 2 material covers gradients, non-maximum suppression, and hysteresis, directly used through OpenCV Canny. MediaPipe, 3-NN/voting, and the supplementary librosa audio methods are outside components or methods whose course coverage was not verified. The implementation separates features, experiments, video output, and audio diagnostics.')

story.append(PageBreak())
heading('3. Dataset and evaluation protocol')
add('We downloaded a deterministic five-class subset of dduka/guitar-chords at revision 4781653: 300 training images, 100 validation images, and 63 test images. Test support is G:14, C:14, D:15, Em:10, Am:10. Source labels and supplied splits are inherited. The repository records exact file paths and SHA-256 hashes and provides a pinned downloader; raw training images are not redistributed.')
add('Exact decoded-image duplicates and shared Roboflow source filenames are checked across splits; none were found in this subset. However, player identities and source takes are unavailable, and near-duplicates/background cues may remain. The test split was inspected during development. These are exploratory image results, not a fresh blind test or evidence of generalization to new players.')
heading('4. Measured baseline and development iterations')
rows=[['Configuration','Correct / 63','Accuracy','Macro F1']]
for name,result in [('Landmark baseline',base['test_baseline']),('Landmarks + local edges',base['test_iteration']),('Direct intensity, no tracker',app['test_intensity_only']),('Intensity + Canny edges',app['test_appearance'])]:
 rows.append([name,str(round(result['accuracy']*63)),f'{result["accuracy"]:.1%}',f'{result["macro_f1"]:.3f}'])
table(rows,[260,90,83,83])
add('<b>Failure diagnosis:</b> MediaPipe detected hands in only 50/300 training, 16/100 validation, and 12/63 test images. Adding edges after detection left overall accuracy unchanged. The detector is a bottleneck, so the next iteration removes that dependency and classifies the image region directly.')
add('<b>Controlled feature comparison:</b> The direct intensity classifier achieves 46/63 correct. Adding edges reaches 48/63, a gain of two images (3.2 percentage points). Edge weight 1.0 was selected from {0.25, 0.5, 1, 2} by validation macro F1, with k fixed at 3. This small gain is preliminary; it is not a statistically established improvement. The change helps C but reduces Em recall, showing a tradeoff rather than uniform gains.')
story.append(Image(str(OUT/'confusion.png'),width=425,height=162.5,hAlign='CENTER'))
add('Figure 1. Confusion matrix for the intensity + Canny iteration on all 63 test images. In particular, 4 of 10 Em examples become Am. Occluded-versus-visible results are not reported because reliable visibility annotations are absent.','SmallCustom')

story.append(PageBreak())
heading('5. Real-video test, audio check, and limitations')
add(f'A licensed 20-second excerpt of Bernd Voss\'s <i>Copito Blues</i> [3] completed all {video["frames"]} frames at about {video["processing_fps_including_encoding"]:.0f} processed frames/s on the local macOS arm64 machine, including annotation/encoding. This is one offline run on 480 x 320 input, not a live-camera latency benchmark. Predictions mostly collapse to G/unknown. The clip has no verified labels and may contain unsupported chords; we do not claim successful transcription.')
add('An independent 36-template audio chroma check found 8 non-ambiguous one-second windows, all disagreeing with the visual majority, and 12 ambiguous windows. Audio estimates include E and E7. These estimates are not ground truth, but they reinforce the need for a labeled video test and better handling of unsupported chords. Audio is never supplied to the visual classifier.')
add('A separate tuning utility uses librosa pYIN [4] to estimate one selected open string and report cents sharp/flat relative to A4=440 Hz. Tests cover all six strings, synthetic +/-25-cent offsets, silence, and a published isolated-note tuning reference [5]. It is not a polyphonic tuner. The full local suite contains 25 passing unit/integration tests; these verify software behavior rather than general video accuracy.')
heading('6. Improvements, milestones, and proposed responsibilities')
table([['When','Milestone / evidence','Lead (proposed)'],['Oct 12-25; first TA meeting','Collect separate labeled takes for all five chords; audit framing and labels; reserve unseen takes/players.','Amiel: data and labels'],['By Nov 20 midterm','At least 3 further measured iterations: crop/alignment; feature/classifier comparison; temporal filtering with chord-change latency.','Sachith: features/models; Will: evaluation'],['Nov 21-Dec 6 demo','Further iterations: occlusion stress test; unknown-chord rejection; improve video interaction/runtime. Prepare 5-minute demo.','All; Will integrates'],['Dec 7-10 final report','Document at least 3 iterations beyond midterm; package results, code, demo, lessons learned; audit claims.','All']],[105,309,102])
add('<b>Immediate data need:</b> At minimum, record three independent 5-10-second takes per chord, one per train/validation/test split, plus a labeled progression. Add players and viewpoints before claiming generalization. Report accuracy, macro F1, detection/rejection coverage, progression edit distance, and switch latency. <b>TA request:</b> guidance on the scope of the appearance fallback and the evidence needed for an occlusion claim.','SmallCustom')
add('<b>References and attribution.</b> [1] Zhang et al., <i>MediaPipe Hands</i> (2020), arxiv.org/abs/2006.10214. [2] dduka/guitar-chords, huggingface.co/datasets/dduka/guitar-chords; upstream school / guztiart datasets credited in data/SOURCES.md. [3] Bernd Voss, <i>Copito Blues guitar</i>, Wikimedia Commons, CC BY 2.0; excerpted, audio separated, predictions added. [4] librosa.org: pYIN and chroma_stft documentation. [5] Evil berry, <i>Standard-Stimmung.ogg</i>, Wikimedia Commons, public domain. Course reference: CIS 5810 Homework 2, Canny Edge Detection.','SmallCustom')
add('<b>AI-use disclosure.</b> OpenAI Codex generated the initial code, unit/integration tests, experiment scripts, and this draft; assisted with source discovery; and executed local checks. Generated implementation and prose were used directly. Team review and proposed member-duty confirmation remain necessary before submission.','SmallCustom')

def footer(canvas,doc):
 canvas.setStrokeColor(colors.HexColor('#bfd2d0'));canvas.line(48,40,564,40)
 canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#46606a'))
 canvas.drawString(48,28,'Group 26 | CIS 5810 | Proposal draft')
 canvas.drawRightString(564,28,str(doc.page))

doc=SimpleDocTemplate(str(OUT/'group26_project_proposal_draft.pdf'),pagesize=letter,rightMargin=48,leftMargin=48,topMargin=42,bottomMargin=50,title='Guitar Chord Tab Creator - Final Project Proposal',author='Group 26: Amiel Shah, Sachith Mankala, Will Sanz')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT/'group26_project_proposal_draft.pdf')
