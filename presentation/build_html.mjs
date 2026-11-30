// Build a standalone browser presentation from the same scene as the PPTX.
// Usage: node presentation/build_html.mjs
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {buildScene} from './scene.mjs';
import {buildResearchPlanScene} from './research_plan_scene.mjs';
import {buildEmbeddingScene,mainSlideCount} from './embedding_scene.mjs';
import {labs} from './labs.mjs';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const short=process.argv.includes('--short');
const embeddings=process.argv.includes('--embeddings');
if((short&&embeddings)||process.argv.slice(2).some(arg=>!['--short','--embeddings'].includes(arg)))throw new Error('Usage: node presentation/build_html.mjs [--short | --embeddings]');
const input=embeddings?'presentation/image_video_embeddings.json':short?'presentation/research_intro.json':'presentation/slides.json';
const deckTitle=embeddings?'Image and Video Embeddings':'Multimodal LLMs and Efficient Attention';
const slides=JSON.parse(await fs.readFile(path.join(root,input),'utf8'));
const mainCount=embeddings?mainSlideCount(slides):slides.length;

class Shape {
  constructor(spec){this.spec=spec;this.content={value:'',style:{}};}
  set text(value){this.content.value=String(value)}
  get text(){return this.content}
}
class Slide {
  constructor(){this.elements=[];this.background={};this.speakerNotes={};
    this.shapes={add:spec=>{const shape=new Shape(spec);this.elements.push({type:'shape',shape});return shape}};
    this.images={add:spec=>this.elements.push({type:'image',spec})};
  }
}
const built=[];
const p={slides:{add:()=>{const s=new Slide();built.push(s);return s}}};
await (embeddings?buildEmbeddingScene:short?buildResearchPlanScene:buildScene)(root,slides,p);
if(built.length!==slides.length)throw new Error('Slide count mismatch');
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pos=p=>`left:${p.left||0}px;top:${p.top||0}px;width:${p.width||0}px;height:${p.height||0}px;`;
const alt={
 'complexity.png':'N tokens result in N squared scores',
 'softmax.png':'Attention of Q, K, V is the softmax of scaled Q times K transpose plus mask, multiplied by V',
 'flash1.png':'Updated maximum is the maximum of the old maximum and the scores in the new tile',
 'flash2.png':'Updated normalizer rescales the old sum and adds the new tile',
 'flash3.png':'Updated weighted value sum rescales the old sum and adds the new tile',
 'linear1.png':'S at t equals previous S plus mapped key outer product value',
 'linear2.png':'z at t equals previous z plus mapped key',
 'linear3.png':'Output equals mapped query times S divided by mapped query times z',
 'toy_inputs.png':'Two synthetic images and their predicted left and right answers'
};
function renderElement(el){
 if(el.type==='image'){
   const {spec}=el; const data=Buffer.from(spec.blob).toString('base64');
   return `<img class="visual" style="${pos(spec.position)}object-fit:${esc(spec.fit||'contain')}" src="data:${esc(spec.contentType)};base64,${data}" alt="${esc(alt[spec.alt]||spec.alt||'')}" draggable="false">`;
 }
 const {spec,content}=el.shape; const style=pos(spec.position);
 if(spec.geometry==='textbox'){
   const st=content.style||{};const align=st.alignment||'left';
   const css=`${style}font-family:'${esc(st.typeface||'IBM Plex Sans')}',sans-serif;font-size:${Number(st.fontSize)||20}px;color:${esc(st.color||'#102A43')};font-weight:${st.bold?700:400};text-align:${esc(align)};`;
   if(/^https?:\/\/[^\s]+$/.test(content.value))return `<a class="textbox" href="${esc(content.value)}" target="_blank" rel="noopener noreferrer" style="${css}text-decoration:underline;text-underline-offset:5px"><div>${esc(content.value)}</div></a>`;
   return `<div class="textbox" style="${css}"><div>${esc(content.value)}</div></div>`;
 }
 const fill=spec.fill==='none'?'transparent':(spec.fill||'transparent');
 const stroke=spec.line?.fill==='none'?'transparent':(spec.line?.fill||'transparent');
 const border=Number(spec.line?.width)||0;
 return `<div class="shape" aria-hidden="true" style="${style}background:${esc(fill)};border:${border}px solid ${esc(stroke)}"></div>`;
}
const demoMarkup=`<div class="patch-demo" aria-label="Interactive image patch demo">
<div class="patch-controls"><label>Sample image<select data-patch="source"><option value="rocket">Landscape · rocket</option><option value="astronaut">Square · astronaut</option><option value="hopper">Portrait · Hopper</option></select></label><label>Preprocessing<select data-patch="mode"><option value="crop">Center crop</option><option value="pad">Keep ratio + pad</option></select></label><label>Resolution<select data-patch="size"><option value="336">336 px</option><option value="224">224 px</option></select></label><label>Patch size<select data-patch="patch"><option value="14">14 px</option><option value="28">28 px</option><option value="16">16 px</option></select></label><label>Use your own image<input data-patch="file" type="file" accept="image/*"></label><div class="hint">Runs locally · no upload</div></div>
<div class="patch-columns"><div class="patch-column"><h3>1. Original image</h3><div class="sub" data-patch="source-info"></div><div class="patch-frame"><canvas data-patch="original"></canvas></div><div class="patch-foot" data-patch="mode-info"></div></div><div class="patch-column"><h3>2. Resize, then split</h3><div class="sub" data-patch="grid-info"></div><div class="patch-frame"><div class="grid-wrap" tabindex="0" role="application" aria-label="Select a patch with arrow keys"><canvas data-patch="processed"></canvas><canvas data-patch="grid" class="overlay"></canvas></div></div><div class="patch-foot">Click the grid or use arrow keys to select a patch.</div></div><div class="patch-column"><h3>3. One patch → one vector</h3><div class="sub">Selected region, magnified</div><div class="patch-detail"><canvas data-patch="closeup"></canvas><div class="patch-details" data-patch="patch-info"></div></div><div class="patch-foot">RGB values are raw input; learned weights create features.</div></div></div></div>`;
const hasRealVideo=slides.some(s=>s.visual==='real_video_file');
const realVideoMarkup=hasRealVideo?`<div class="real-media" aria-label="Real video input example"><video controls muted playsinline preload="metadata" aria-label="Four-second preview of the sampled cockatoo video" style="position:absolute;left:65px;top:235px;width:320px;height:180px;background:#102a43" poster="data:image/jpeg;base64,${Buffer.from(await fs.readFile(path.join(root,'presentation/assets/media/run/frame-0.jpg'))).toString('base64')}"><source src="data:video/mp4;base64,${Buffer.from(await fs.readFile(path.join(root,'presentation/assets/media/run/video-preview.mp4'))).toString('base64')}" type="video/mp4">Sampled frames remain visible if video playback is unavailable.</video>${[0,1,2,3].map((t,i)=>`<button class="frame-seek" type="button" data-seek="${t}" aria-label="Show video at ${t} seconds" title="Show video at ${t} seconds" style="left:${480+i*180}px;top:235px;width:134px;height:181px"></button>`).join('')}</div>`:'';
function relatedSlides(index) {
 const current = slides[index];
 const key = current.id || current.visual;
 const links = [];
 if (current.detailOf) {
  const parent = slides.findIndex(s => (s.id || s.visual) === current.detailOf);
  if (parent < 0) throw new Error('Missing parent slide: ' + current.detailOf);
  links.push([parent, '← Return to slide ' + (parent + 1)]);
 } else {
  slides.forEach((s, i) => {
   if (s.detailOf && s.detailOf === key) links.push([i, s.detailLabel + ' →']);
  });
 }
 if (!links.length) return '';
 return '<nav class="slide-links" aria-label="Related slides">' + links.map(([i, label]) =>
  `<a href="#slide-${i + 1}" data-page="${i}">${esc(label)}</a>`).join('') + '</nav>';
}
const sections=built.map((s,i)=>`<section class="slide" id="slide-${i+1}" data-number="${i+1}" aria-label="${esc(`${i+1}. ${slides[i].title}`)}"${i?' hidden':''}>${s.elements.map(renderElement).join('')}${slides[i].kind==='patch_demo'?demoMarkup:slides[i].kind==='lab'?(labs[slides[i].visual]||''):''}${slides[i].visual==='real_video_file'?realVideoMarkup:''}${embeddings?relatedSlides(i):''}</section>`).join('\n');
const b64=async p=>Buffer.from(await fs.readFile(path.join(root,p))).toString('base64');
const [serif,sans,sansBold,mono]=await Promise.all([
 b64('slides/fonts/SourceSerif4-Semibold.ttf'),b64('slides/fonts/IBMPlexSans-Regular.ttf'),
 b64('slides/fonts/IBMPlexSans-SemiBold.ttf'),b64('slides/fonts/IBMPlexMono-Regular.ttf')
]);
const labsCss=await fs.readFile(path.join(root,'presentation/labs.css'),'utf8');
const labsJs=await fs.readFile(path.join(root,'presentation/labs.js'),'utf8');
const demoCss=await fs.readFile(path.join(root,'presentation/patch_demo.css'),'utf8');
const demoJs=await fs.readFile(path.join(root,'presentation/patch_demo.js'),'utf8');
const patchDemoImages=Object.fromEntries(await Promise.all(['rocket.jpg','astronaut.png','hopper.jpg'].map(async name=>[name.split('.')[0],`data:image/${name.endsWith('.png')?'png':'jpeg'};base64,${await b64('presentation/assets/photos/'+name)}`])));
const json=JSON.stringify(slides.map(s=>({title:s.title,topic:s.topic,note:s.note,source:s.source,backup:s.backup}))).replace(/</g,'\\u003c');
const html=`<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${deckTitle}</title><link rel="icon" href="data:,">
<style>
@font-face{font-family:'Source Serif 4';font-weight:400 800;src:url(data:font/ttf;base64,${serif}) format('truetype')}
@font-face{font-family:'IBM Plex Sans';font-weight:400;src:url(data:font/ttf;base64,${sans}) format('truetype')}
@font-face{font-family:'IBM Plex Sans';font-weight:600 800;src:url(data:font/ttf;base64,${sansBold}) format('truetype')}
@font-face{font-family:'IBM Plex Mono';font-weight:400 800;src:url(data:font/ttf;base64,${mono}) format('truetype')}
*{box-sizing:border-box}html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#14283a;color:#edf5f7;font-family:'IBM Plex Sans',sans-serif}
button,input{font:inherit}button{cursor:pointer}.toolbar{height:58px;display:flex;align-items:center;gap:10px;padding:8px 18px;background:#102a43;border-bottom:1px solid #365364;position:relative;z-index:10}.brand{font-size:15px;font-weight:700;white-space:nowrap;margin-right:auto;color:#f2fafb}.toolbar button{border:1px solid #65828e;border-radius:5px;background:#1d4255;color:white;padding:7px 11px;line-height:1.2;white-space:nowrap}.toolbar button:hover,.toolbar button:focus-visible{background:#076d73;outline:2px solid #8bd4d2;outline-offset:2px}.toolbar button[aria-pressed=true]{background:#007d82}.navgroup{display:flex;align-items:center;gap:7px}.counter{min-width:72px;text-align:center;font-variant-numeric:tabular-nums;font-size:14px;color:#e5f3f5}.shortcut{color:#c2d7dc;font-size:12px;white-space:nowrap}
#viewer{position:absolute;left:0;right:0;top:58px;bottom:0;overflow:hidden}body.notes-open #viewer{right:min(430px,40vw)}.deck{position:absolute;width:1280px;height:720px;transform-origin:top left;box-shadow:0 8px 38px #0005;background:#f7fafc}.slide{position:absolute;inset:0;background:#f7fafc;color:#102a43;overflow:hidden}.slide[hidden]{display:none}.shape,.textbox,.visual{position:absolute}.textbox{display:flex;align-items:center;overflow:hidden;line-height:1.17;padding:2px 6px}.textbox>div{width:100%;white-space:pre-wrap;overflow-wrap:normal}.visual{display:block}.progress{position:fixed;z-index:15;bottom:0;left:0;height:4px;background:#4ac4bb;width:0;transition:width .15s}
.notes{position:fixed;z-index:9;right:0;top:58px;bottom:0;width:min(430px,40vw);background:#f7fafc;color:#102a43;border-left:1px solid #a8c5cc;overflow:auto;padding:24px;display:none}.notes.open{display:block}.notes h2{font-size:18px;margin:0 0 16px;color:#007d82}.notes h3{font-size:20px;line-height:1.3;margin:0 0 18px}.notes p{font-size:16px;line-height:1.8;white-space:pre-wrap;margin:0 0 20px}.notes .source{font-size:14px;color:#465e6d;line-height:1.6;overflow-wrap:anywhere}.notes a{color:#006e75}
#overview{border:0;border-radius:8px;padding:0;width:min(820px,92vw);max-height:80vh;box-shadow:0 15px 60px #0008;color:#102a43;background:#f7fafc}#overview::backdrop{background:#081a29bd}.overview-head{position:sticky;top:0;background:#f7fafc;padding:20px 22px;border-bottom:1px solid #cedfe4;display:flex;justify-content:space-between;align-items:center}.overview-head h2{margin:0;font-size:21px}.overview-head button{background:none;border:1px solid #90a9b3;border-radius:4px;padding:7px 10px;color:#102a43}.overview-list{padding:12px 22px 22px;display:grid;grid-template-columns:1fr 1fr;gap:8px}.overview-list button{font-size:14px;text-align:left;background:white;color:#102a43;border:1px solid #d3e0e5;border-radius:4px;padding:10px;line-height:1.3}.overview-list button:hover,.overview-list button:focus-visible{border-color:#007d82;outline:2px solid #9ad5d2}.overview-list b{color:#007d82;margin-right:8px}
@media(max-width:780px){.toolbar{gap:5px;padding:7px}.brand,.shortcut{display:none}.toolbar button{padding:7px}.counter{min-width:58px}.notes{width:100%;top:58px}body.notes-open #viewer{right:0}.overview-list{grid-template-columns:1fr}}
.slide-links{position:absolute;left:70px;top:644px;display:flex;gap:26px;font-size:18px}.slide-links a{color:#006b70;text-underline-offset:3px}.slide-links a:focus-visible{outline:2px solid #007d82}
${demoCss}
${labsCss}
.frame-seek{position:absolute;cursor:pointer;border:2px solid transparent;background:transparent;padding:0;border-radius:0}.frame-seek:hover,.frame-seek:focus-visible{border-color:#007d82;outline:2px solid #007d82;outline-offset:3px}.real-media video:focus-visible{outline:3px solid #007d82;outline-offset:3px}
@media print{html,body{overflow:visible;background:white;height:auto} .toolbar,.notes,.progress{display:none!important}#viewer{position:static;overflow:visible}.deck{position:static!important;width:auto!important;height:auto!important;transform:none!important;box-shadow:none}.slide,.slide[hidden]{position:relative;display:block!important;width:1280px;height:720px;page-break-after:always;print-color-adjust:exact;-webkit-print-color-adjust:exact}@page{size:13.333in 7.5in;margin:0}}
</style></head><body>
<header class="toolbar"><div class="brand">${embeddings?'IMAGE + VIDEO · EMBEDDINGS':"MULTIMODAL LLM · "+(short?'RESEARCH PLAN':'STUDY')}</div><div class="navgroup"><button id="prev" aria-label="이전 슬라이드">← 이전</button><span class="counter" id="counter" aria-live="polite">1 / ${mainCount}</span><button id="next" aria-label="다음 슬라이드">다음 →</button></div><button id="contents">목차</button><button id="toggle-notes" aria-pressed="false">발표자 노트</button><button id="fullscreen">전체화면</button><span class="shortcut">← → 이동 · N 노트 · F 전체화면</span></header>
<main id="viewer"><div id="deck" class="deck">${sections}</div></main>
<aside class="notes" id="notes" aria-label="발표자 노트"><h2>발표자 노트</h2><h3 id="note-title"></h3><p id="note-body"></p><div class="source" id="note-source"></div></aside>
<dialog id="overview" aria-labelledby="overview-title"><div class="overview-head"><h2 id="overview-title">슬라이드 목차</h2><button id="close-overview">닫기</button></div><div id="overview-list" class="overview-list"></div></dialog><div class="progress" id="progress"></div>
<script>
'use strict';
const data=${json};
const items=Array.from(document.querySelectorAll('.slide'));const deck=document.getElementById('deck');const viewer=document.getElementById('viewer');const counter=document.getElementById('counter');const noteTitle=document.getElementById('note-title');const noteBody=document.getElementById('note-body');const noteSource=document.getElementById('note-source');const notes=document.getElementById('notes');const notesBtn=document.getElementById('toggle-notes');const overview=document.getElementById('overview');const overviewList=document.getElementById('overview-list');const progress=document.getElementById('progress');let current=0;
function fit(){const w=viewer.clientWidth,h=viewer.clientHeight;const scale=Math.min((w-24)/1280,(h-24)/720);deck.style.left=((w-1280*scale)/2)+'px';deck.style.top=((h-720*scale)/2)+'px';deck.style.transform='scale('+Math.max(.05,scale)+')'}
function sourceText(s){noteSource.replaceChildren();if(!s)return;const label=document.createElement('strong');label.textContent='출처: ';noteSource.append(label);const parts=s.split(/(https?:\\/\\/[^\\s·]+)/g);for(const part of parts){if(/^https?:\\/\\//.test(part)){const a=document.createElement('a');a.href=part;a.textContent=part;a.target='_blank';a.rel='noopener noreferrer';noteSource.append(a)}else noteSource.append(document.createTextNode(part))}}
const mainCount=${mainCount};
function sectionEnd(){return current<mainCount?mainCount-1:items.length-1}
function numberLabel(i){return i<mainCount?String(i+1):'A'+(i-mainCount+1)}
function show(index){
 current=Math.max(0,Math.min(items.length-1,index));
 items.forEach((el,i)=>{el.hidden=i!==current;if(el.hidden)el.querySelectorAll('video').forEach(v=>v.pause())});
 const appendix=current>=mainCount;
 const total=appendix?items.length-mainCount:mainCount;
 const page=appendix?current-mainCount+1:current+1;
 counter.textContent=numberLabel(current)+' / '+total;
 noteTitle.textContent=numberLabel(current)+'. '+data[current].title;
 noteBody.textContent=data[current].note;
 sourceText(data[current].source);
 progress.style.width=(page/total*100)+'%';
 document.title=counter.textContent+' · '+${JSON.stringify(deckTitle)};
 try{history.replaceState(null,'','#slide-'+(current+1))}catch(e){}
 document.getElementById('prev').disabled=current===0;
 document.getElementById('next').disabled=current===sectionEnd();
}
function nextPage(){show(Math.min(current+1,sectionEnd()))}
function toggleNotes(force){const open=typeof force==='boolean'?force:!notes.classList.contains('open');notes.classList.toggle('open',open);document.body.classList.toggle('notes-open',open);notesBtn.setAttribute('aria-pressed',String(open));fit()}
async function fullscreen(){try{if(!document.fullscreenElement)await document.documentElement.requestFullscreen();else await document.exitFullscreen()}catch(e){alert('이 브라우저에서는 전체화면을 사용할 수 없습니다.')}}
data.forEach((s,i)=>{const b=document.createElement('button');const n=document.createElement('b');n.textContent=numberLabel(i).padStart(2,'0');b.append(n,document.createTextNode(s.title+(s.backup?' (Backup)':'')));b.addEventListener('click',()=>{overview.close();show(i)});overviewList.append(b)});
document.querySelectorAll('.slide-links a').forEach(link=>link.addEventListener('click',e=>{if(e.button!==0||e.metaKey||e.ctrlKey||e.shiftKey||e.altKey)return;e.preventDefault();show(Number(link.dataset.page));document.getElementById('next').focus()}));
document.getElementById('prev').addEventListener('click',()=>show(current-1));document.getElementById('next').addEventListener('click',nextPage);notesBtn.addEventListener('click',()=>toggleNotes());document.getElementById('fullscreen').addEventListener('click',fullscreen);document.getElementById('contents').addEventListener('click',()=>overview.showModal());document.getElementById('close-overview').addEventListener('click',()=>overview.close());
document.addEventListener('keydown',e=>{if(overview.open)return;if(['INPUT','TEXTAREA','SELECT','VIDEO'].includes(document.activeElement.tagName)||document.activeElement.closest('.real-media'))return;if(document.activeElement.closest('.lab') && e.key===' ')return;if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();nextPage()}else if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(current-1)}else if(e.key==='Home'){e.preventDefault();show(0)}else if(e.key==='End'){e.preventDefault();show(sectionEnd())}else if(e.key.toLowerCase()==='n'){e.preventDefault();toggleNotes()}else if(e.key.toLowerCase()==='f'){e.preventDefault();fullscreen()}});
const patchDemoImages=${JSON.stringify(patchDemoImages)};
${demoJs}
${labsJs}
document.querySelectorAll('.real-media').forEach(root=>{const video=root.querySelector('video');root.querySelectorAll('[data-seek]').forEach(button=>button.addEventListener('click',()=>{const seek=()=>{video.pause();video.currentTime=Number(button.dataset.seek)};if(video.readyState>=1)seek();else{video.addEventListener('loadedmetadata',seek,{once:true});video.load()}}))});
window.addEventListener('resize',fit);document.addEventListener('fullscreenchange',fit);let initial=/^#slide-(\\d+)$/.exec(location.hash);show(initial&&Number(initial[1])<=items.length?Number(initial[1])-1:0);fit();
</script></body></html>`;
const output=path.join(root,embeddings?'slides/image-video-embeddings.html':short?'slides/research-introduction.html':'slides/multimodal-attention.html');await fs.writeFile(output,html,'utf8');
console.log(`Built ${built.length} editable HTML slides: ${output} (${Buffer.byteLength(html)} bytes)`);
