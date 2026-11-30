import fs from 'node:fs/promises';
import path from 'node:path';
import {drawFeedbackDiagram} from './feedback_diagrams.mjs';
export async function buildScene(root,data,p,mainCount=data.length){
const C={navy:'#102A43',body:'#344E5C',muted:'#587183',bg:'#F7FAFC',teal:'#007D82',line:'#B3CED3',light:'#E8F2F5',mid:'#C4E2E4',white:'#FFFFFF',gray:'#E4EAEE',blue:'#BCD3E2',dark:'#1A5266'};
const titleFont='Source Serif 4',font='IBM Plex Sans',mono='IBM Plex Mono';
function rect(s,x,y,w,h,fill,stroke='none',sw=0){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:stroke,width:sw}})}
function text(s,t,x,y,w,h,size=20,color=C.navy,bold=false,f=font,align='left'){
 const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=t;a.text.style={typeface:f,fontSize:size,color,bold,verticalAlignment:'middle',alignment:align,wrap:true};return a;
}
function block(s,label,x,y,w,h,fill=C.light,sz=20,color=C.navy){rect(s,x,y,w,h,fill,C.line,1);text(s,label,x+4,y+2,w-8,h-4,sz,color,true,font,'center')}
function arr(s,x,y,dir='→'){text(s,dir,x,y,38,38,28,C.teal,true,font,'center')}
function tag(s,t,x,y,w=240){text(s,t,x,y,w,28,15,C.muted,true)}
async function pic(s,file,x,y,w,h,fit='contain'){let b=await fs.readFile(path.join(root,'presentation/assets',file));s.images.add({blob:new Uint8Array(b),contentType:/\.jpe?g$/i.test(file)?'image/jpeg':'image/png',position:{left:x,top:y,width:w,height:h},fit,alt:file})}
async function videoResults(){return JSON.parse(await fs.readFile(path.join(root,'advanced/results/video/results.json'),'utf8'))}
async function diagram(s,id){
 if(id.startsWith('feedback_')){
  await drawFeedbackDiagram({root,s,C,text,rect,block,arr,pic,font,mono},id);
  return;
 }
 switch(id){
 case 'video_sampling_detail': {
  const r=await videoResults();
  text(s,'The file: 20 source frames / second',65,171,1140,43,27,C.navy,true);
  for(let i=0;i<4;i++){
   await pic(s,'../../advanced/results/video/sample-'+String(i*4).padStart(2,'0')+'.jpg',320+i*210,228,150,84);
   text(s,i+' s',320+i*210,311,150,32,19,C.body,false,font,'center');
  }
  r.patch_projection.sampling.forEach((c,row)=>{
   const y=356+row*65;
   text(s,c.sample_fps+' fps',65,y,115,40,24,C.navy,true);
   text(s,c.frame_count+' frames',171,y,135,40,21,C.body);
   rect(s,320,y+19,840,2,C.line);
   for(const second of c.sample_seconds)rect(s,320+second*210,y+3,7,34,C.teal);
  });
  text(s,'Same interval: 0 ≤ t < 4 seconds',320,518,850,34,21,C.body);
  break;
 }
 case 'video_rgb_batch': {
  const r=await videoResults(),c=r.patch_projection.sampling[0];
  text(s,'Pack four RGB frames',65,171,330,43,27,C.navy,true);
  text(s,'One shared Conv2d',445,171,345,43,27,C.navy,true);
  text(s,'Restore time, then flatten',835,171,380,43,26,C.navy,true);
  for(let i=0;i<4;i++)await pic(s,'media/run/frame-'+i+'-crop.jpg',65+(i%2)*103,231+Math.floor(i/2)*81,76,76);
  arr(s,335,287);block(s,'32 filters\n14 × 14, stride 14',445,246,295,118,C.white,24);arr(s,770,287);
  for(let t=0;t<4;t++)for(let j=0;j<8;j++)rect(s,851+j*38,235+t*37,33,29,t%2?C.light:C.mid,C.line,1);
  text(s,'[4, 3, 336, 336]',65,408,335,43,22,C.navy,true,mono);
  text(s,'[4, 576, 32]',445,408,345,43,22,C.navy,true,mono);
  text(s,'Random weights, shared by all frames',445,370,345,32,18,C.muted);
  text(s,'[1, 4, 576, 32]',835,396,380,37,22,C.navy,true,mono);
  text(s,'→ [1, 2304, 32]',835,435,380,37,22,C.teal,true,mono);
  rect(s,61,488,1155,68,C.light);
  text(s,'frames = video.reshape(B*T, Ch, H, W)\nx = patch(frames).flatten(2).transpose(1,2)\ntokens = x.reshape(B,T,576,32).flatten(1,2)',76,487,1120,70,18,C.navy,false,mono);
  break;
 }
 case 'video_budget_result': {
  const r=await videoResults();
  await pic(s,'video-results/sampling-budget.png',65,171,740,370);
  text(s,'Output tensor storage',850,171,355,43,27,C.navy,true);
  r.patch_projection.sampling.forEach((c,i)=>{
   text(s,c.frame_count+' frames',850,236+i*77,160,38,23,C.body);
   text(s,(c.token_storage_bytes/1048576).toFixed(2)+' MiB',1008,236+i*77,200,38,25,C.teal,true);
  });
  text(s,'Float32 token values only\nModel and activations excluded',850,478,355,71,19,C.muted);
  break;
 }
 case 'video_clip_embeddings': {
  const r=await videoResults();
  text(s,'Official CLIP preprocessing',65,171,565,43,27,C.navy,true);
  text(s,'32×32 px patches → 49 patches + CLS',65,216,555,35,22,C.body);
  block(s,'4 RGB frames\n224 × 224',65,280,215,105,C.light,23);arr(s,282,313);
  block(s,'Pretrained\nCLIP ViT-B/32',335,280,270,105,C.white,25);
  text(s,'4 frames × 512 features',65,412,555,43,27,C.teal,true);
  text(s,'out = model(**inputs)\nz = out.image_embeds[:4]',65,465,555,77,22,C.navy,false,mono);
  text(s,'Measured frame similarity',680,171,525,43,27,C.navy,true);
  await pic(s,'video-results/frame-similarity.png',655,214,560,337);
  break;
 }
 case 'video_text_result': {
  await pic(s,'video-results/text-matching.png',60,175,1160,375);
  break;
 }
 case 'video_order_result': {
  const r=await videoResults();
  text(s,'Keep the frames, reverse their order',65,171,730,43,27,C.navy,true);
  text(s,'Mean pooling',860,171,350,43,27,C.navy,true);
  text(s,'Forward',65,250,160,43,24,C.navy,true);
  text(s,'Reversed',65,405,160,43,24,C.navy,true);
  for(let row=0;row<2;row++)for(let i=0;i<4;i++){
   const t=row?3-i:i,x=230+i*139,y=235+row*155;
   await pic(s,'../../advanced/results/video/sample-'+String(t*4).padStart(2,'0')+'.jpg',x,y,119,67);
   text(s,t+' s',x,y+71,119,32,18,C.body,false,font,'center');
  }
  arr(s,798,250);arr(s,798,405);
  block(s,'512-D mean vector',860,239,345,77,C.light,24);
  block(s,'Same within 1e−7',860,394,345,77,C.mid,24);
  text(s,'Mean Δmax = '+r.order_test.mean_pool_max_abs_difference.toExponential(2),65,510,555,42,22,C.body);
  text(s,'Sequence Δmax = '+r.order_test.ordered_sequence_max_abs_difference.toExponential(2),650,510,560,42,22,C.body);
  break;
 }
 case 'real_image_file': {
  const r=JSON.parse(await fs.readFile(path.join(root,'presentation/assets/media/run/results.json'),'utf8'));
  text(s,'JPEG file',65,171,300,43,27,C.navy,true);
  text(s,'RGB + center crop',410,171,300,43,27,C.navy,true);
  text(s,'One patch → 32 values',720,171,490,43,27,C.navy,true);
  await pic(s,'photos/rocket.jpg',65,235,260,174);
  text(s,'rocket.jpg · '+r.image.source_size_wh.join(' × ')+' px',65,418,330,43,21,C.body);
  arr(s,346,295);
  await pic(s,'media/run/image-crop.jpg',410,235,200,200);
  for(let i=1;i<24;i++){rect(s,410+i*200/24,235,.5,200,C.white);rect(s,410,235+i*200/24,200,.5,C.white);}
  rect(s,510,335,200/24,200/24,'none',C.teal,3);
  text(s,'[1, 3, 336, 336]',400,443,300,43,21,C.navy,true,mono);
  arr(s,650,295);
  await pic(s,'media/run/image-patch.png',720,235,112,112);
  arr(s,850,263);block(s,'Untrained\nConv2d',910,235,260,90,C.white,23);
  text(s,'First 6 of 32 components',720,353,490,34,22,C.navy,true);
  const v=r.image.first_six_features.map(x=>x.toFixed(3));
  text(s,'['+v.slice(0,3).join(', ')+',\n '+v.slice(3).join(', ')+', …]',720,391,490,72,22,C.body,false,mono);
  text(s,'[1, 576, 32]',720,481,490,56,28,C.teal,true,mono);
  text(s,'patch(pixels).flatten(2).transpose(1,2)',65,502,625,44,20,C.navy,false,mono);
  break;
 }
 case 'real_video_file': {
  const r=JSON.parse(await fs.readFile(path.join(root,'presentation/assets/media/run/results.json'),'utf8'));
  text(s,'MP4 file',65,171,330,43,27,C.navy,true);
  text(s,'Sample at 0, 1, 2 and 3 seconds',480,171,730,43,27,C.navy,true);
  // The HTML player overlays this exact poster rectangle.
  await pic(s,'media/run/frame-0.jpg',65,235,320,180);
  text(s,r.video.duration_seconds+' s source · '+r.video.fps+' fps',65,423,350,37,22,C.body);

  text(s,'Play the clip or select a sampled frame',65,517,380,35,17,C.muted);
  arr(s,413,293);
  for(let i=0;i<4;i++){
   const x=480+i*180;
   await pic(s,'media/run/frame-'+i+'-crop.jpg',x,235,134,134);
   for(let k=1;k<24;k++){rect(s,x+k*134/24,235,.5,134,C.white);rect(s,x,235+k*134/24,134,.5,C.white);}
   text(s,'t = '+r.video.sampled_seconds[i]+' s',x,377,134,39,21,C.navy,true,font,'center');
  }
  text(s,'Each frame uses the same RGB patch filters.',480,433,730,43,24,C.body);
  text(s,'4 frames × 576 patches = 2,304 vectors',480,484,730,56,30,C.teal,true);
  break;
 }
 case 'shared_patch_filters': {
  text(s,'Pixel values',65,170,310,43,27,C.navy,true);
  text(s,'Two example filters',465,170,400,43,27,C.navy,true);
  text(s,'Feature vectors',920,170,295,43,27,C.navy,true);
  const grid=(values,x,y,fill)=>values.forEach((v,i)=>block(s,String(v),x+(i%2)*48,y+Math.floor(i/2)*48,44,44,fill,21));
  text(s,'A',65,252,40,43,23,C.navy,true);grid([1,3,0,4],118,242,C.blue);
  text(s,'Uneven',65,339,220,32,20,C.body);
  text(s,'B',65,411,40,43,23,C.navy,true);grid([5,5,5,5],118,401,C.light);
  text(s,'Uniform',65,498,220,32,20,C.body);
  arr(s,310,313);
  text(s,'Pixel sum',455,222,170,35,22,C.navy,true);grid([1,1,1,1],477,268,C.light);
  text(s,'Right − left',655,222,195,35,22,C.navy,true);grid([-1,1,-1,1],677,268,C.mid);
  text(s,'For patch A:',440,386,400,35,22,C.navy,true);
  text(s,'Sum: 1 + 3 + 0 + 4 = 8\nR − L: (3 + 4) − (1 + 0) = 6',440,425,430,83,21,C.body);
  arr(s,866,313);
  text(s,'Sum',968,222,95,32,20,C.muted,true,font,'center');text(s,'R − L',1072,222,95,32,20,C.muted,true,font,'center');
  text(s,'A',920,268,38,43,23,C.navy,true);block(s,'8',968,260,95,58,C.blue,25);block(s,'6',1072,260,95,58,C.mid,25);
  text(s,'B',920,411,38,43,23,C.navy,true);block(s,'20',968,403,95,58,C.light,25);block(s,'0',1072,403,95,58,C.mid,25);
  text(s,'Uniform patch → no left/right difference',904,476,305,68,21,C.body,false,font,'center');
  text(s,'Example weights; actual filters are learned.',440,514,445,36,19,C.muted);
  break;
 }
 case 'conv_tensor_flow': {
  text(s,'RGB image',65,165,235,43,26,C.navy,true);
  text(s,'Conv2d',365,165,245,43,26,C.navy,true);
  text(s,'flatten(2)',673,165,245,43,25,C.navy,true,mono);
  text(s,'transpose(1,2)',980,165,235,43,23,C.navy,true,mono);
  await pic(s,'photos/astronaut.png',65,225,158,158);
  rect(s,65+53,225+59,158/24,158/24,'none',C.teal,3);arr(s,274,281);
  text(s,'D = 32 (chosen width)',358,207,270,31,18,C.muted);
  for(let j=2;j>=0;j--){const x=370+j*14,y=263-j*12;rect(s,x,y,114,114,j===0?C.mid:C.light,C.line,1);if(j===0)for(let k=1;k<6;k++){rect(s,x+k*114/6,y,.7,114,C.white);rect(s,x,y+k*114/6,114,.7,C.white);}}
  arr(s,588,281);
  for(let r=0;r<3;r++)for(let c=0;c<8;c++)rect(s,678+c*25,248+r*37,22,32,[C.blue,C.mid,C.gray][r]);
  arr(s,902,281);
  for(let r=0;r<8;r++)for(let c=0;c<3;c++)rect(s,1014+c*46,222+r*21,41,18,[C.blue,C.mid,C.gray][c]);
  text(s,'B = 1: one image',58,383,270,34,20,C.body);
  text(s,'32 filters → 32 values / patch',358,383,270,34,18,C.body);
  text(s,'24 × 24 → N = 576',667,383,260,34,20,C.body);
  text(s,'One row per patch',980,396,235,32,20,C.body);
  text(s,'[1, 3, 336, 336]',58,422,270,34,21,C.navy,true,mono);
  text(s,'[1, 32, 24, 24]',358,422,270,34,21,C.navy,true,mono);
  text(s,'[1, 32, 576]',667,422,250,34,21,C.navy,true,mono);
  text(s,'[1, 576, 32]',980,422,235,34,21,C.navy,true,mono);
  text(s,'[B, Ch, H, W]',58,454,270,29,20,C.muted,false,mono);
  text(s,'[B, D, H/P, W/P]',358,454,270,29,20,C.muted,false,mono);
  text(s,'[B, D, N]',667,454,250,29,20,C.muted,false,mono);
  text(s,'[B, N, D]',980,454,235,29,20,C.muted,false,mono);
  rect(s,61,495,1155,59,C.light);
  text(s,'patch = nn.Conv2d(3, 32, kernel_size=14, stride=14)\nx = patch(pixels).flatten(2).transpose(1, 2)',76,495,1120,58,20,C.navy,false,mono);
  break;
 }
 case 'vit_spatial_attention': {
  text(s,'Spatial patches',65,170,300,43,27,C.navy,true);
  text(s,'Patch + position',420,170,360,43,27,C.navy,true);
  text(s,'Global self-attention',875,170,340,43,27,C.navy,true);
  await pic(s,'photos/astronaut.png',65,234,220,220);
  rect(s,175,234,2,220,C.white);rect(s,65,344,220,2,C.white);
  for(let i=0;i<4;i++)block(s,'P'+(i+1),75+(i%2)*110,244+Math.floor(i/2)*110,45,35,C.bg,18);
  arr(s,330,319);
  for(let i=0;i<4;i++){
   const y=232+i*53;block(s,'P'+(i+1),420,y,95,43,C.blue,22);
   text(s,'+',528,y,38,43,25,C.navy,true,font,'center');block(s,'E'+(i+1),579,y,95,43,C.mid,22);
  }
  text(s,'Learned position per patch',410,456,390,45,22,C.body);
  arr(s,777,319);
  for(let i=0;i<4;i++){
   text(s,'P'+(i+1),903+i*64,219,58,30,17,C.muted,true,font,'center');
   text(s,'P'+(i+1),848,259+i*43,48,35,17,C.muted,true,font,'center');
   for(let j=0;j<4;j++)rect(s,906+j*64,260+i*43,54,35,i===0?C.teal:C.light,C.line,1);
  }
  text(s,'P1 can read P1, P2, P3 and P4',846,454,367,51,21,C.body);
  text(s,'ViT: all patches visible     GPT: causal visibility',65,514,1140,39,24,C.navy,true);
  break;
 }
 case 'resolution_coverage': {
  text(s,'Fixed square: crop the sides',65,171,545,43,27,C.navy,true);
  text(s,'Variable shape: keep the view',670,171,545,43,27,C.navy,true);
  await pic(s,'photos/rocket.jpg',65,276,140,94);
  rect(s,88,276,94,94,'none',C.teal,2);arr(s,236,300);
  await pic(s,'photos/rocket.jpg',310,222,200,200,'cover');
  for(let j=1;j<24;j++){
   rect(s,310+j*200/24,222,.5,200,C.white);
   rect(s,310,222+j*200/24,200,.5,C.white);
  }
  await pic(s,'photos/rocket.jpg',670,276,140,94);arr(s,835,300);
  await pic(s,'photos/rocket.jpg',905,222,300,200);
  for(let j=1;j<36;j++)rect(s,905+j*300/36,222,.5,200,C.white);
  for(let j=1;j<24;j++)rect(s,905,222+j*200/24,300,.5,C.white);
  text(s,'Side content is lost',65,434,545,40,25,C.navy,true);
  text(s,'336 × 336 px → 576 patches',65,476,545,35,23,C.body);
  text(s,'Fixed count at this resolution',65,515,545,32,21,C.muted);
  text(s,'Full view is retained',670,434,545,40,25,C.navy,true);
  text(s,'336 × 504 px → 864 patches',670,476,545,35,23,C.body);
  text(s,'Count depends on the resized shape',670,515,545,32,21,C.muted);
  break;
 }
 case 'projector_rows': {
  text(s,'576 patch vectors from the encoder',65,167,480,45,25,C.navy,true);
  text(s,'Projector',541,167,195,45,25,C.navy,true,font,'center');
  text(s,'576 GPT-width vectors',825,167,390,45,25,C.navy,true);
  const samples=[0,75,300,575];
  for(let row=0;row<samples.length;row++){
   const y=223+row*24;
   text(s,'P'+samples[row],56,y-2,54,27,16,C.muted,true);
   for(let k=0;k<32;k++)rect(s,112+k*9,y,8,19,row%2?C.light:C.blue);
   for(let k=0;k<48;k++)rect(s,825+k*8,y,7,19,row%2?C.light:C.mid);
  }
  arr(s,440,247);block(s,'MLP\n32 → 48 → 48',506,222,265,92,C.white,24);arr(s,780,247);
  text(s,'32 features · 4 example rows shown',65,320,365,33,20,C.body);
  text(s,'48 values per patch or text token',825,320,390,33,20,C.body);
  rect(s,65,365,1144,2,C.line);
  text(s,'Context given to the decoder',267,377,658,35,22,C.muted,true);
  text(s,'Next-token target',972,377,240,35,22,C.muted,true);
  const cases=[
   ['Earlier GPT','Every effort moves you','forward'],
   ['TinyVLM','576 patch vectors + BOS + question (578 positions)','LEFT'],
  ];
  cases.forEach(([label,context,target],i)=>{
   const y=426+i*62;
   text(s,label,65,y,195,45,24,C.navy,true);
   text(s,context,267,y,640,45,23,C.body);
   arr(s,916,y+3);
   text(s,target,972,y,237,45,26,C.teal,true);
  });
  break;
 }
 case 'image_question_sequence': {
  text(s,'Visual prefix: four image vectors',65,171,650,43,27,C.navy,true);
  text(s,'Text: BOS + question',820,171,390,43,27,C.navy,true);
  text(s,'BOS = Beginning of Sequence',820,207,390,29,18,C.muted);
  for(let i=0;i<4;i++)block(s,'V'+(i+1),65+i*120,236,110,63,C.mid,23);
  block(s,'BOS',820,236,110,63,C.gray,22);block(s,'Question',940,236,140,63,C.gray,22);
  text(s,'Prefix = image vectors placed before the text',65,307,650,40,22,C.body);
  text(s,'“Which side is bright?”',820,307,390,40,21,C.body);
  text(s,'Concatenate → one decoder input',65,365,780,43,28,C.teal,true);
  const labels=['V1','V2','V3','V4','BOS','Question'];
  labels.forEach((label,i)=>block(s,label,65+i*132,431,120,63,i<4?C.mid:C.gray,22));
  arr(s,873,443);block(s,'GPT\nDECODER',940,419,265,87,C.white,25);
  text(s,'4 visual + 2 text = 6 positions',65,511,640,43,25,C.navy,true);
  text(s,'Every vector has width 48',750,511,460,43,24,C.body);
  break;
 }
 case 'answer_training': {
  text(s,'Training example: the bright side is LEFT',65,171,1140,43,27,C.navy,true);
  const inputs=['V1','V2','V3','V4','BOS','Question','LEFT'];
  text(s,'INPUT',65,249,120,60,23,C.navy,true);
  inputs.forEach((label,i)=>block(s,label,200+i*135,248,124,63,i<4?C.mid:C.gray,22));
  text(s,'Context positions: no target loss',200,330,640,43,24,C.muted);
  for(const i of [5,6])text(s,'↓',240+i*135,330,44,43,30,C.teal,true,font,'center');
  text(s,'TARGET',65,390,120,60,23,C.navy,true);
  for(let i=0;i<7;i++)block(s,i===5?'LEFT':i===6?'EOS':'—',200+i*135,389,124,63,i<5?C.bg:C.teal,24,i<5?C.muted:C.white);
  text(s,'LEFT: answer    EOS: end of answer',200,474,1000,43,25,C.navy,true);
  text(s,'The question position predicts LEFT; LEFT predicts EOS.',200,518,1000,36,22,C.body);
  break;
 }
 case 'video_pipeline': {
  text(s,'Video clip',65,171,240,43,27,C.navy,true);
  for(let i=0;i<6;i++){
   const x=65+(i%3)*76,y=235+Math.floor(i/3)*83;
   rect(s,x,y,68,57,i%2?C.gray:C.light,i%2?C.line:C.teal,i%2?1:2);
   rect(s,x+7+i*7,y+10,10,10,i%2?C.line:C.teal);
   text(s,'t='+i,x,y+29,68,28,16,C.body,false,font,'center');
  }
  arr(s,289,278);block(s,'SAMPLE\nFRAMES',338,256,170,97,C.white,24);arr(s,510,278);
  text(s,'Sampled frames',550,171,250,43,27,C.navy,true);
  for(const [j,i] of [0,2,4].entries()){
   const x=555+j*70;rect(s,x,249,63,98,C.light,C.teal,1);
   rect(s,x+6+i*8,266,10,10,C.teal);
   text(s,'t='+i,x,305,63,33,18,C.body,false,font,'center');
  }
  arr(s,773,278);block(s,'SHARED\nIMAGE\nENCODER',820,241,175,127,C.white,23);arr(s,1005,278);
  text(s,'Visual tokens',1052,171,165,70,26,C.navy,true);
  for(let r=0;r<3;r++)for(let c=0;c<4;c++)rect(s,1065+c*35,248+r*41,28,30,r%2?C.mid:C.light,C.line,1);
  text(s,'Select t = 0, 2, 4',322,393,212,56,21,C.body,false,font,'center');
  text(s,'Keep frame order',550,393,245,56,21,C.body,false,font,'center');
  text(s,'Reuse one encoder',803,393,210,56,21,C.body,false,font,'center');
  text(s,'4 patches / frame',1040,393,177,56,20,C.body,false,font,'center');
  text(s,'3 sampled frames × 4 patches = 12 visual tokens',65,496,1145,49,29,C.teal,true);
  break;
 }
 case 'visual_pipeline': {
  tag(s,'VISUAL INPUT',65,179,400);
  await pic(s,'photos/astronaut.png',65,230,135,135);
  arr(s,216,271);
  block(s,'PATCH\nPROJECTION',270,238,180,110,C.white,24);arr(s,466,271);
  block(s,'VISION\nENCODER',520,238,185,110,C.white,24);arr(s,720,271);
  block(s,'PROJECTOR',775,238,175,110,C.mid,24);arr(s,965,271);
  block(s,'GPT\nDECODER',1020,238,185,110,C.white,24);
  text(s,'Image',65,375,135,42,23,C.navy,true,font,'center');
  text(s,'Local patches',270,365,180,56,21,C.body,false,font,'center');
  text(s,'Patch relations',520,365,185,56,21,C.body,false,font,'center');
  text(s,'LLM input width',775,365,175,56,21,C.body,false,font,'center');
  block(s,'QUESTION',775,463,175,64,C.gray,22);arr(s,965,476);
  block(s,'TEXT\nEMBEDDING',1020,451,185,88,C.gray,22);
  rect(s,1111,389,2,61,C.teal);text(s,'↑',1094,352,38,42,29,C.teal,false,font,'center');
  text(s,'Image features + question embeddings',65,469,646,57,28,C.teal,true);
  break;
 }
 case 'rgb_patch_tensor': {
  const red='#F2D7D2',green='#D9E8DE',blue='#D9E6F0';
  text(s,'RGB image',65,171,205,40,24,C.navy,true);
  text(s,'One patch',336,171,190,40,24,C.navy,true);
  text(s,'Flatten RGB',548,171,295,40,24,C.navy,true);
  text(s,'Patch matrix',932,171,278,40,24,C.navy,true);
  await pic(s,'feedback-results/rocket-crop.png',65,224,200,200);
  for(let j=1;j<24;j++){
   rect(s,65+j*200/24,224,.7,200,C.white);
   rect(s,65,224+j*200/24,200,.7,C.white);
  }
  rect(s,65+12*200/24,224+12*200/24,200/24,200/24,'none',C.teal,3);
  text(s,'336 × 336 px image\n24 × 24 = 576 patches',65,429,265,64,20,C.body);
  arr(s,282,301);
  for(const [x,y,fill] of [[376,237,blue],[358,255,green],[340,273,red]]){
   rect(s,x,y,108,108,fill,C.line,1);
  }
  text(s,'B',485,234,32,34,20,C.navy,true);
  text(s,'G',467,257,32,34,20,C.navy,true);
  text(s,'R',346,280,40,34,23,C.navy,true);
  text(s,'14 × 14',347,329,94,36,20,C.navy,true,font,'center');
  text(s,'14 × 14 = 196 px\nper color channel',332,404,210,72,20,C.body);
  arr(s,499,301);
  for(let j=0;j<3;j++){
   rect(s,551+j*91,285,88,54,[red,green,blue][j],C.line,1);
   text(s,['R: 196','G: 196','B: 196'][j],552+j*91,292,86,40,18,C.navy,true,font,'center');
  }
  text(s,'3 × 196 = 588 values',548,363,295,54,23,C.navy,true);
  text(s,'channel → row → column',548,417,300,38,19,C.body);
  arr(s,850,301);
  const matrixX=961,matrixW=245;
  for(const [label,y] of [['P0',224],['P1',270],['P575',383]]){
   text(s,label,890,y,70,37,18,C.muted,true,font,'right');
   for(let j=0;j<3;j++)rect(s,matrixX+j*matrixW/3,y,matrixW/3-2,37,[red,green,blue][j],C.line,1);
  }
  text(s,'⋮',1056,324,50,43,30,C.muted,false,font,'center');
  text(s,'576 rows × 588 values',921,432,293,35,21,C.navy,true);
  rect(s,61,499,1155,51,C.light);
  text(s,'patches = F.unfold(pixels, 14, stride=14).transpose(1, 2)',76,505,1120,39,21,C.navy,false,mono);
  break;
 }
 case 'roadmap':
  tag(s,'QUESTION 1',65,182);block(s,'IMAGE / VIDEO',65,218,185,62,C.light);arr(s,260,230);block(s,'VISUAL TOKENS',305,218,190,62,C.mid);arr(s,510,230);block(s,'GPT INPUT',555,218,165,62,C.blue);
  tag(s,'QUESTION 2',65,335);block(s,'LONG SEQUENCE',65,370,185,62,C.light);arr(s,260,380);block(s,'ATTENTION',305,370,190,62,C.mid);arr(s,510,380);block(s,'OUTPUT',555,370,165,62,C.blue);break;
 case 'modalities':
  block(s,'IMAGE',75,185,150,62,C.mid);block(s,'TEXT',75,292,150,62,C.light);block(s,'VIDEO',75,399,150,62,C.blue);
  arr(s,242,199);arr(s,242,306);arr(s,242,413);block(s,'MULTIMODAL\nMODEL',310,260,225,132,C.white,23);arr(s,548,305);block(s,'TEXT\nANSWER',595,280,130,86,C.mid);break;
 case 'token_types':
  tag(s,'TEXT PATH',65,190);block(s,'TOKEN ID',65,230,145,65,C.light);arr(s,220,242);block(s,'EMBEDDING',270,230,170,65,C.white);arr(s,450,242);block(s,'VECTOR',500,230,165,65,C.mid);
  tag(s,'VISUAL PATH',65,340);block(s,'PATCH',65,380,145,65,C.blue);arr(s,220,392);block(s,'ENCODER +\nPROJECTOR',270,372,170,80,C.white,18);arr(s,450,392);block(s,'VECTOR',500,380,165,65,C.mid);break;
 case 'patch_def':
  tag(s,'8 × 8 PIXEL IMAGE',82,174,300);for(let y=0;y<2;y++)for(let x=0;x<2;x++)block(s,'PATCH '+(y*2+x+1),82+x*132,215+y*115,128,110,(x+y)%2?C.mid:C.blue,17);
  arr(s,370,288);block(s,'FOUR\nPATCHES',430,255,205,115,C.white,25);tag(s,'4 × 4 pixels per patch',85,462,350);break;
 case 'resolution_compare':
  tag(s,'FIXED CENTER CROP',65,176,310);tag(s,'DYNAMIC RESOLUTION',400,176,310);
  block(s,'336 × 336',65,225,260,100,C.blue,25);block(s,'VARIABLE\nHEIGHT × WIDTH',400,225,260,100,C.mid,23);
  text(s,'24 × 24 = 576 patches',65,355,265,60,20,C.body,true,font,'center');text(s,'patch count varies',400,355,260,60,20,C.body,true,font,'center');break;
 case 'patch_embed':
  tag(s,'IMAGE PATCHES',70,178);for(let y=0;y<2;y++)for(let x=0;x<2;x++)block(s,'P'+(y*2+x+1),70+x*90,214+y*90,84,84,(x+y)%2?C.mid:C.blue,19);
  arr(s,265,286);block(s,'SHARED\nPROJECTION',310,250,155,98,C.white,18);arr(s,475,286);
  for(let i=0;i<4;i++)block(s,'V'+(i+1),525,207+i*55,126,46,C.mid,18);tag(s,'width 32',535,447,140);break;
 case 'encoder':
  tag(s,'PATCH VECTORS',64,190);for(let i=0;i<4;i++)block(s,'P'+(i+1),68+i*68,235,59,56,C.blue,17);
  arr(s,353,245);block(s,'VISION\nTRANSFORMER',398,210,174,106,C.white,18);arr(s,584,245);
  for(let i=0;i<4;i++)block(s,'H'+(i+1),642,200+i*50,68,40,C.mid,16);text(s,'bidirectional attention',355,365,300,34,19,C.body,true);break;
 case 'projector':
  tag(s,'VISION FEATURES',70,184);block(s,'4 vectors\nwidth 32',70,233,170,103,C.blue,21);arr(s,250,263);block(s,'MLP\nPROJECTOR',300,233,175,103,C.white,20);arr(s,484,263);block(s,'4 vectors\nwidth 48',532,233,170,103,C.mid,21);tag(s,'vision width',80,362);tag(s,'decoder width',540,362);break;
 case 'concat':
  tag(s,'ONE DECODER INPUT SEQUENCE',68,195,500);
  for(let i=0;i<7;i++){let labels=['V1','V2','V3','V4','BOS','Q','A'];block(s,labels[i],66+i*91,252,84,67,i<4?C.mid:C.gray,19)}
  text(s,'visual prefix',100,352,250,37,20,C.teal,true,font,'center');text(s,'text embeddings',470,352,245,37,20,C.body,true,font,'center');
  text(s,'All vectors have the same feature width.',70,425,630,39,20,C.body,false);break;
 case 'loss_mask':
  tag(s,'PREDICTION POSITIONS',67,178,440);
  {let labs=['V1','V2','V3','V4','BOS','Q','A'], targets=['—','—','—','—','—','A','EOS'];
  text(s,'INPUT',65,225,85,40,17,C.body,true);text(s,'TARGET',65,315,85,40,17,C.body,true);
  for(let i=0;i<7;i++){let x=155+i*75;block(s,labs[i],x,214,69,60,i<4?C.mid:C.gray,17);block(s,targets[i],x,304,69,60,i>4?C.mid:C.white,17)}}
  text(s,'—  ignored by cross-entropy',156,410,435,32,18,C.body);break;
 case 'video':
  tag(s,'SAMPLED FRAMES',65,176);for(let i=0;i<3;i++){block(s,'FRAME '+(i+1),70+i*165,230,135,105,[C.blue,C.mid,C.gray][i],18);text(s,['EARLIER','MIDDLE','LATER'][i],70+i*165,350,135,30,15,C.muted,true,font,'center');if(i<2)arr(s,207+i*165,266)}
  text(s,'sampled from a time-ordered video',70,420,570,35,20,C.body);break;
 case 'video_patches':
  tag(s,'3 FRAMES × 4 PATCHES',65,175,440);
  for(let j=0;j<3;j++){let x=70+j*205;block(s,'FRAME '+(j+1),x,215,165,53,[C.blue,C.mid,C.gray][j],17);text(s,'↓',x+66,270,35,35,24,C.teal,true,font,'center');for(let i=0;i<4;i++)block(s,String(i+1),x+i*40,314,36,46,C.white,15)}
  text(s,'4 + 4 + 4 visual tokens',75,425,570,38,22,C.navy,true);break;
 case 'qkv':
  tag(s,'CURRENT POSITION',65,180,300);block(s,'QUERY',65,220,135,58,C.mid,18);arr(s,208,230);block(s,'SCORE\n+ SOFTMAX',255,212,162,75,C.white,18);arr(s,427,230);block(s,'WEIGHTS',475,220,145,58,C.blue,18);
  tag(s,'EARLIER POSITIONS',65,438,300);block(s,'KEYS',65,365,135,58,C.light,18);rect(s,132,325,2,40,C.teal);rect(s,132,325,205,2,C.teal);rect(s,335,305,2,20,C.teal);text(s,'↑',318,289,34,34,24,C.teal,true,font,'center');
  block(s,'VALUES',255,365,162,58,C.light,18);arr(s,427,375);text(s,'↓',525,299,38,38,26,C.teal,true,font,'center');block(s,'WEIGHTED\nOUTPUT',475,355,165,78,C.mid,18);break;
 case 'causal':
  tag(s,'KEY POSITIONS →',193,176,300);text(s,'QUERY',65,290,80,35,16,C.muted,true);
  for(let r=0;r<5;r++)for(let c=0;c<5;c++){let active=c<=r;rect(s,158+c*72,220+r*53,67,48,active?(r===3?C.teal:C.mid):C.gray,C.bg,2);text(s,active?'✓':'×',158+c*72,220+r*53,67,48,19,active&&r===3?C.white:C.body,true,font,'center')}
  text(s,'past / present',535,258,150,35,19,C.teal,true);text(s,'future: masked',535,306,150,35,19,C.body,true);break;
 case 'flash_tiles':
  tag(s,'CONCEPTUAL SCORE GRID',64,175,440);
  for(let r=0;r<4;r++)for(let c=0;c<4;c++){let col=(r===2&&c===1)?C.teal:((c<=r)?C.mid:C.gray);rect(s,70+c*70,218+r*65,65,60,col,C.bg,2)}
  arr(s,365,310);block(s,'ONE TILE\nON-CHIP',415,275,180,95,C.white,21);arr(s,605,305);text(s,'update\noutput',650,286,82,75,18,C.navy,true);
  text(s,'full grid is not stored',70,490,325,27,16,C.muted);break;
 case 'online':
  block(s,'OLD STATE\nm, ℓ, u',65,240,175,100,C.blue,21);arr(s,247,270);block(s,'COMBINE\nCURRENT TILE',295,240,190,100,C.white,19);arr(s,495,270);block(s,'NEW STATE\nm′, ℓ′, u′',545,240,175,100,C.mid,21);
  text(s,'repeat for each tile',190,405,430,35,21,C.body,true,font,'center');break;
 case 'kernel':
  block(s,'QUERY q',65,195,140,60,C.blue,18);block(s,'KEY k',65,342,140,60,C.light,18);arr(s,210,205);arr(s,210,352);block(s,'FEATURE\nMAP φ',258,185,150,78,C.white,19);block(s,'FEATURE\nMAP φ',258,332,150,78,C.white,19);arr(s,418,205);arr(s,418,352);block(s,'KERNEL\nSIMILARITY',475,250,185,110,C.mid,20);break;
 case 'state':
  block(s,'kₜ + vₜ',66,195,145,70,C.blue,20);arr(s,218,211);block(s,'UPDATE\nS AND z\nWITH PRIOR STATE',267,178,175,104,C.white,17);arr(s,452,210);block(s,'NEW\nSTATE',505,190,165,78,C.mid,19);
  block(s,'qₜ',66,365,145,65,C.light,21);arr(s,218,378);block(s,'READ\nSTATE',267,348,175,98,C.white,20);arr(s,452,378);block(s,'OUTPUT',505,365,165,65,C.mid,19);rect(s,586,268,2,42,C.teal);rect(s,354,309,234,2,C.teal);rect(s,354,309,2,24,C.teal);text(s,'↓',339,313,35,35,24,C.teal,true,font,'center');break;
 case 'compare':
  tag(s,'FLASHATTENTION',64,175,310);tag(s,'LINEAR ATTENTION',386,175,310);
  block(s,'DENSE\nSOFTMAX',65,223,250,90,C.blue,22);block(s,'KERNEL /\nSTATE',386,223,250,90,C.mid,22);
  text(s,'tiling + online softmax',65,344,270,60,19,C.body,true,font,'center');text(s,'feature map + recurrence',386,344,270,60,19,C.body,true,font,'center');break;
 case 'delta':
  block(s,'PREVIOUS\nSTATE',63,225,145,85,C.blue,19);arr(s,214,246);block(s,'GATE',260,225,115,85,C.white,19);arr(s,382,246);block(s,'DELTA\nCORRECTION',430,225,158,85,C.white,18);arr(s,590,246);block(s,'NEW\nSTATE',635,225,110,85,C.mid,17);text(s,'key + value',437,350,160,32,19,C.body,true,font,'center');text(s,'↑',488,315,35,33,24,C.teal,true,font,'center');break;
 case 'hybrid':
  tag(s,'ILLUSTRATIVE LAYER MIX',65,178,460);for(let i=0;i<4;i++)block(s,i===3?'ATTENTION':'GATED\nDELTA',65+i*163,238,150,98,i===3?C.blue:C.mid,18);
  text(s,'3 state-based layers',65,370,470,35,20,C.body,true);text(s,'1 attention layer',530,370,200,35,20,C.body,true);break;
 case 'names':
  tag(s,'MODEL FAMILY',65,176);block(s,'GEMINI\nFLASH',65,225,250,105,C.blue,24);tag(s,'ATTENTION ALGORITHM',388,176,300);block(s,'FLASH\nATTENTION',388,225,250,105,C.mid,24);
  text(s,'accepts multimodal input',65,365,250,45,18,C.body,false,font,'center');text(s,'computes dense softmax',388,365,250,45,18,C.body,false,font,'center');break;
 case 'qwen_video_input':
  tag(s,'QWEN2-VL · VIDEO INPUT PATH',65,179,650);
  block(s,'2-FRAME\nTUBES',65,230,174,91,C.light,23);arr(s,241,253);
  block(s,'VISION\nTRANSFORMER',285,230,188,91,C.white,21);arr(s,479,253);
  block(s,'SPATIAL\nMERGER',523,230,188,91,C.mid,23);
  tag(s,'ADJACENT 2 × 2 FEATURES',65,365,405);
  for(let j=0;j<2;j++)for(let k=0;k<2;k++)block(s,'',75+k*62,407+j*48,58,44,C.light,18);
  arr(s,225,431);block(s,'ONE LLM\nVISUAL TOKEN',286,414,235,79,C.mid,21);
  text(s,'M-RoPE: time · height · width',65,518,655,35,21,C.body,true);break;
 default: throw Error('Unknown diagram '+id);
 }
}
for(let i=0;i<data.length;i++){
 const d=data[i],s=p.slides.add();s.background.fill=C.bg;
 if(d.kind==='cover'){
  rect(s,64,69,90,5,C.teal);text(s,d.label||'BUILD A LARGE LANGUAGE MODEL · EXTENSION',64,91,1100,35,17,C.teal,true);
  text(s,d.title,62,190,1130,100,56,C.navy,true,titleFont);text(s,d.visual,65,320,1090,55,26,C.body);
  if(d.take){rect(s,65,478,6,72,C.teal);text(s,d.take,89,474,1080,78,27,C.navy,true);}
  if(d.repository){text(s,'CODE + DATA · GITHUB',65,472,1080,32,17,C.muted,true);text(s,d.repository,65,511,1130,52,25,C.teal);}
 }else{
  text(s,d.topic,60,16,1080,25,14,C.teal,true);
  const hsize=d.title.length>53?37:42;
  text(s,d.title,56,47,1150,79,hsize,C.navy,true,titleFont);
  rect(s,59,140,1158,2,C.line);
  if(d.kind==='diagram'||d.kind==='wide_diagram')await diagram(s,d.visual);
  if(d.kind==='code'){
   rect(s,58,173,680,345,C.light);rect(s,58,173,4,345,C.teal);
   const longest=Math.max(...d.visual.split('\n').map(v=>v.length));
   const size=longest>47?20:(longest>40?22:24);
   text(s,d.visual,77,182,646,320,size,C.navy,false,mono);
  }
  if(d.kind==='image')await pic(s,d.visual,58,173,690,330);
  if(d.kind==='math')await pic(s,d.visual+'.png',64,230,665,132);
  if(d.kind==='math3')for(let j=0;j<d.visual.length;j++)await pic(s,d.visual[j]+'.png',66,168+j*110,666,94);
  if(d.kind==='conclusion'){
   d.rows.forEach((r,j)=>{let y=157+j*82;rect(s,64,y+7,5,51,j<3?C.teal:'#A0B5C1');text(s,r[0],83,y,1120,37,26,C.navy,true);text(s,r[1],84,y+37,1120,30,20,C.body)});
  }else{
   if(d.kind!=='patch_demo' && d.kind!=='lab' && d.kind!=='wide_diagram')d.rows.forEach((r,j)=>{let y=170+j*117;rect(s,770,y+8,4,52,C.teal);text(s,r[0],789,y,420,47,r[0].length>36?22:24,C.navy,true);text(s,r[1],789,y+49,420,54,20,C.body)});
   if(d.take){rect(s,60,562,1158,2,C.line);text(s,d.take,65,574,1138,71,d.take.length>88?21:25,C.teal,true)}
  }
  const number=i<mainCount?String(i+1).padStart(2,'0')+' / '+mainCount:'A'+(i-mainCount+1)+' / '+(data.length-mainCount);
  text(s,(d.credit||d.source||'Implementation study')+'  ·  '+number,61,675,1150,22,12,C.muted);
 }
 s.speakerNotes.text=d.note+'\n\n'+(d.source?'출처: '+d.source:'');
}

}
